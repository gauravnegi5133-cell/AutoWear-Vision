import io
import streamlit as st
import serial
import serial.tools.list_ports
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
from datetime import datetime
import time
import json
# --------------------------------------------------
# 1. PROJECT SETTINGS
# --------------------------------------------------

APP_NAME = "AutoWear Vision"

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
PROCESSED_DIR = BASE_DIR / "processed"
RESULTS_DIR = BASE_DIR / "results"
CALIBRATION_DIR = BASE_DIR / "calibration"

for folder in [DATA_DIR, PROCESSED_DIR, RESULTS_DIR, CALIBRATION_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

CALIBRATION_FILE = CALIBRATION_DIR / "calibration.json"
RESULTS_FILE = RESULTS_DIR / "inspection_results.csv"

st.set_page_config(page_title=APP_NAME, page_icon="🔬", layout="wide")
st.title("🔬 AutoWear Vision")
st.subheader("Automated Surface Inspection of Tribological Test Specimens")
st.caption(
    "Rotary specimen positioning, microscope image analysis "
    "and surface inspection record management."
)

# --------------------------------------------------
# 2. SESSION STATE
# --------------------------------------------------

if "arduino" not in st.session_state:
    st.session_state.arduino = None
if "last_message" not in st.session_state:
    st.session_state.last_message = "Not connected"
if "homed" not in st.session_state:
    st.session_state.homed = False
if "latest_analysis" not in st.session_state:
    st.session_state.latest_analysis = None

# --------------------------------------------------
# 3. ARDUINO HELPERS
# --------------------------------------------------

def get_ports():
    return [
        {"label": f"{p.device} - {p.description}", "port": p.device}
        for p in serial.tools.list_ports.comports()
    ]


def connect_arduino(port):
    try:
        if st.session_state.arduino is not None:
            try:
                st.session_state.arduino.close()
            except Exception:
                pass

        board = serial.Serial(port=port, baudrate=115200, timeout=1)
        time.sleep(2)  # Arduino Uno may reset when serial opens.
        board.reset_input_buffer()

        st.session_state.arduino = board
        st.session_state.last_message = "Arduino connected"
        st.session_state.homed = False
        return True, "Arduino connected successfully."
    except Exception as error:
        st.session_state.arduino = None
        return False, str(error)


def disconnect_arduino():
    try:
        if st.session_state.arduino is not None:
            st.session_state.arduino.close()
    except Exception:
        pass

    st.session_state.arduino = None
    st.session_state.homed = False
    st.session_state.last_message = "Disconnected"


def send_command(command, wait_seconds=5):
    board = st.session_state.arduino

    if board is None or not board.is_open:
        return ["ERROR: Arduino is not connected"]

    try:
        board.reset_input_buffer()
        board.write((command + "\n").encode("utf-8"))
        board.flush()

        received = []
        start = time.time()

        while time.time() - start < wait_seconds:
            line = board.readline().decode("utf-8", errors="ignore").strip()
            if line:
                received.append(line)

                if line.startswith("ERROR"):
                    break
                if line in ["HOME_OK", "JOG_DONE", "STOP_REQUESTED", "MOVE_STOPPED"]:
                    break
                if line.startswith("CURRENT_SLOT="):
                    break

            time.sleep(0.02)

        if not received:
            received.append("No response received")

        st.session_state.last_message = " | ".join(received)

        if "HOME_OK" in received:
            st.session_state.homed = True
        if any("ERROR" in item for item in received):
            st.session_state.homed = False

        return received
    except Exception as error:
        return [f"Communication error: {error}"]

# --------------------------------------------------
# 4. CALIBRATION AND RESULT STORAGE
# --------------------------------------------------

def load_calibration():
    if CALIBRATION_FILE.exists():
        try:
            with open(CALIBRATION_FILE, "r", encoding="utf-8") as file:
                data = json.load(file)
            value = data.get("pixels_per_mm")
            if value is not None and float(value) > 0:
                return {"pixels_per_mm": float(value)}
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    return {"pixels_per_mm": None}


def save_calibration(pixels_per_mm):
    CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
    data = {"pixels_per_mm": float(pixels_per_mm)}
    with open(CALIBRATION_FILE, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def save_result(record):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    new_row = pd.DataFrame([record])

    if RESULTS_FILE.exists():
        try:
            old = pd.read_csv(RESULTS_FILE)
            updated = pd.concat([old, new_row], ignore_index=True, sort=False)
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            updated = new_row
    else:
        updated = new_row

    updated.to_csv(RESULTS_FILE, index=False)


def area_px_to_mm2(area_px, pixels_per_mm):
    if pixels_per_mm is None or pixels_per_mm <= 0:
        return None
    return float(area_px) / (float(pixels_per_mm) ** 2)

# --------------------------------------------------
# 5. IMAGE ANALYSIS
# --------------------------------------------------

def keep_large_components(mask, min_area_px):
    """Remove connected components smaller than the selected pixel area."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    cleaned = np.zeros(mask.shape, dtype=np.uint8)
    component_areas = []

    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area >= int(min_area_px):
            cleaned[labels == label] = 255
            component_areas.append(area)

    return cleaned, component_areas


def analyze_surface(
    image_rgb,
    pixels_per_mm,
    min_area_px,
    rust_sensitivity,
    scratch_sensitivity,
    scratch_min_aspect
):
    """
    Experimental image-based screening:
    - Rust-like regions: HSV colour threshold.
    - Scratch-like regions: grayscale black-hat morphology.
    Results depend on lighting, focus, surface finish and image framing.
    """

    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    height, width = image_rgb.shape[:2]
    total_image_pixels = int(height * width)

    # ---- A. RUST / CORROSION-LIKE COLOUR SEGMENTATION ----
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)

    # Rust commonly appears orange/brown. These broad ranges are starting
    # values only and should be tuned against manually labelled images.
    rust_hue = (hue <= 25)
    rust_sat = saturation >= int(35 + (100 - rust_sensitivity) * 1.0)
    rust_val = value >= 25

    rust_raw = (rust_hue & rust_sat & rust_val).astype(np.uint8) * 255

    # Avoid tiny colour speckles while retaining larger patches.
    kernel = np.ones((3, 3), np.uint8)
    rust_raw = cv2.morphologyEx(rust_raw, cv2.MORPH_OPEN, kernel)
    rust_raw = cv2.morphologyEx(rust_raw, cv2.MORPH_CLOSE, kernel)
    rust_mask, rust_component_areas = keep_large_components(
        rust_raw, min_area_px
    )

    # ---- B. SCRATCH / WEAR-LIKE FEATURE SEGMENTATION ----
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # Black-hat highlights dark narrow features against a brighter local area.
    # Larger kernel captures broader scratch-like marks.
    blackhat_size = 9 + int((100 - scratch_sensitivity) / 20) * 2
    blackhat_size = max(9, min(17, blackhat_size))
    blackhat_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (blackhat_size, blackhat_size)
    )
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, blackhat_kernel)

    _, scratch_raw = cv2.threshold(
        blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    scratch_raw = cv2.morphologyEx(
        scratch_raw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )

    # Do not count pixels already classified as rust as scratch candidates.
    scratch_raw[rust_mask > 0] = 0
    scratch_mask, _ = keep_large_components(scratch_raw, min_area_px)

    # Keep elongated components as scratch-like candidates.
    contours, _ = cv2.findContours(
        scratch_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    elongated_mask = np.zeros_like(scratch_mask)
    scratch_features = []

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area_px:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        long_side = max(w, h)
        short_side = max(1, min(w, h))
        aspect_ratio = long_side / short_side

        if aspect_ratio >= float(scratch_min_aspect):
            cv2.drawContours(elongated_mask, [contour], -1, 255, -1)
            area_mm2 = area_px_to_mm2(area, pixels_per_mm)
            scratch_features.append({
                "feature_type": "Scratch-like",
                "area_pixels": round(area, 2),
                "area_mm2": round(area_mm2, 5) if area_mm2 is not None else None,
                "width_pixels": int(w),
                "height_pixels": int(h),
                "aspect_ratio": round(aspect_ratio, 2),
                "x_pixel": int(x),
                "y_pixel": int(y)
            })

    # Recompute scratch pixels from retained contours.
    scratch_mask = elongated_mask

    # ---- C. COMBINED AFFECTED AREA ----
    combined_mask = cv2.bitwise_or(rust_mask, scratch_mask)

    rust_pixels = int(cv2.countNonZero(rust_mask))
    scratch_pixels = int(cv2.countNonZero(scratch_mask))
    affected_pixels = int(cv2.countNonZero(combined_mask))

    rust_percent = 100.0 * rust_pixels / total_image_pixels
    scratch_percent = 100.0 * scratch_pixels / total_image_pixels
    affected_percent = 100.0 * affected_pixels / total_image_pixels

    # ---- D. RUST COMPONENT MEASUREMENTS ----
    rust_contours, _ = cv2.findContours(
        rust_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    rust_features = []

    for contour in rust_contours:
        area = float(cv2.contourArea(contour))
        if area < min_area_px:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        area_mm2 = area_px_to_mm2(area, pixels_per_mm)
        rust_features.append({
            "feature_type": "Rust-like",
            "area_pixels": round(area, 2),
            "area_mm2": round(area_mm2, 5) if area_mm2 is not None else None,
            "width_pixels": int(w),
            "height_pixels": int(h),
            "aspect_ratio": round(max(w, h) / max(1, min(w, h)), 2),
            "x_pixel": int(x),
            "y_pixel": int(y)
        })

    # ---- E. ANNOTATION ----
    annotated = image_bgr.copy()
    annotated[rust_mask > 0] = (
        0.55 * annotated[rust_mask > 0] + 0.45 * np.array([0, 165, 255])
    ).astype(np.uint8)
    annotated[scratch_mask > 0] = (
        0.45 * annotated[scratch_mask > 0] + 0.55 * np.array([255, 0, 255])
    ).astype(np.uint8)

    # Draw outlines for easier visual review.
    for contour in rust_contours:
        if cv2.contourArea(contour) >= min_area_px:
            cv2.drawContours(annotated, [contour], -1, (0, 140, 255), 2)
    for item in scratch_features:
        x, y = item["x_pixel"], item["y_pixel"]
        w, h = item["width_pixels"], item["height_pixels"]
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (255, 0, 255), 2)

    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    features = rust_features + scratch_features
    metrics = {
        "image_width_px": width,
        "image_height_px": height,
        "total_image_pixels": total_image_pixels,
        "rust_pixels": rust_pixels,
        "scratch_pixels": scratch_pixels,
        "affected_pixels": affected_pixels,
        "rust_percent": rust_percent,
        "scratch_percent": scratch_percent,
        "affected_percent": affected_percent,
        "rust_area_mm2": area_px_to_mm2(rust_pixels, pixels_per_mm),
        "scratch_area_mm2": area_px_to_mm2(scratch_pixels, pixels_per_mm),
        "affected_area_mm2": area_px_to_mm2(affected_pixels, pixels_per_mm),
        "rust_feature_count": len(rust_features),
        "scratch_feature_count": len(scratch_features),
        "candidate_feature_count": len(features)
    }

    masks = {
        "rust": rust_mask,
        "scratch": scratch_mask,
        "combined": combined_mask
    }

    return annotated_rgb, masks, features, metrics


def grade_surface(affected_percent, grade_a, grade_b, grade_c, grade_d):
    """Configurable visual screening grade; not an engineering pass/fail."""
    if affected_percent <= grade_a:
        return "A - Low visible damage"
    if affected_percent <= grade_b:
        return "B - Minor visible damage"
    if affected_percent <= grade_c:
        return "C - Moderate visible damage"
    if affected_percent <= grade_d:
        return "D - High visible damage"
    return "E - Severe visible damage"


def png_bytes(image_array):
    buffer = io.BytesIO()
    Image.fromarray(image_array).save(buffer, format="PNG")
    return buffer.getvalue()

# --------------------------------------------------
# 6. SIDEBAR: ARDUINO CONNECTION
# --------------------------------------------------

st.sidebar.header("Arduino Motor Control")
available_ports = get_ports()

if available_ports:
    port_labels = [item["label"] for item in available_ports]
    selected_label = st.sidebar.selectbox("Select Arduino COM port", port_labels)
    selected_port = next(
        item["port"] for item in available_ports
        if item["label"] == selected_label
    )

    if st.sidebar.button("Connect Arduino"):
        success, message = connect_arduino(selected_port)
        if success:
            st.sidebar.success(message)
        else:
            st.sidebar.error(message)
else:
    st.sidebar.warning("No serial ports detected. Connect the Arduino.")

if st.session_state.arduino is not None:
    st.sidebar.success("Arduino is connected")
    if st.sidebar.button("Disconnect Arduino"):
        disconnect_arduino()
        st.rerun()
else:
    st.sidebar.info("Arduino is disconnected")

st.sidebar.caption("Controller: Arduino Uno + DRV8825")

# --------------------------------------------------
# 7. MAIN TABS
# --------------------------------------------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Motor Control",
    "Image Inspection",
    "Calibration",
    "Results",
    "Before / After"
])

# --------------------------------------------------
# 8. MOTOR CONTROL
# --------------------------------------------------

with tab1:
    st.header("Rotary Specimen Station")
    left, right = st.columns(2)

    with left:
        st.metric("Number of Specimen Positions", "5")
        st.metric("Angle Per Position", "72 degrees")
    with right:
        st.metric("Full Steps Per Position", "40")
        st.metric(
            "Controller Status",
            "Connected" if st.session_state.arduino else "Disconnected"
        )

    st.info(
        "Before homing, ensure the rotating disc has clearance "
        "and the home switch is correctly positioned."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("HOME / FIND ZERO", use_container_width=True):
            st.write(send_command("HOME", wait_seconds=20))
    with col2:
        if st.button("NEXT SPECIMEN", use_container_width=True):
            st.write(send_command("NEXT", wait_seconds=10))
    with col3:
        if st.button("GET STATUS", use_container_width=True):
            st.write(send_command("STATUS", wait_seconds=3))

    st.divider()
    st.subheader("Select specimen position")
    target = st.selectbox(
        "Choose specimen",
        options=[0, 1, 2, 3, 4],
        format_func=lambda x: f"S0{x + 1}"
    )

    if st.button("MOVE TO SELECTED SPECIMEN"):
        st.write(send_command(f"GOTO {target}", wait_seconds=15))

    st.caption(
        "Position 0 corresponds to S01, position 1 to S02, "
        "and so on. GOTO moves to the selected position."
    )

    st.divider()
    if st.button("SEND STOP COMMAND"):
        st.warning(send_command("STOP", wait_seconds=3))

    st.write("Latest controller message:", st.session_state.last_message)

# --------------------------------------------------
# 9. CALIBRATION
# --------------------------------------------------

with tab3:
    st.header("Microscope Calibration")
    st.write(
        "Use a stage micrometer or another calibrated reference scale. "
        "Calibrate at the same microscope magnification, camera position "
        "and image resolution used for specimen inspection."
    )

    known_distance_um = st.number_input(
        "Known reference distance in micrometres (µm)",
        min_value=1.0, value=1000.0, step=10.0
    )
    measured_pixels = st.number_input(
        "Number of pixels covering that distance",
        min_value=1.0, value=500.0, step=1.0
    )

    if st.button("CALCULATE AND SAVE CALIBRATION"):
        pixels_per_mm = measured_pixels / (known_distance_um / 1000.0)
        try:
            save_calibration(pixels_per_mm)
            st.success(f"Calibration saved: {pixels_per_mm:.3f} pixels/mm")
        except OSError as error:
            st.error(f"Could not save calibration: {error}")

    current_cal = load_calibration()
    if current_cal["pixels_per_mm"]:
        st.metric("Current Calibration", f'{current_cal["pixels_per_mm"]:.3f} px/mm')
    else:
        st.warning("No calibration has been saved yet.")

# --------------------------------------------------
# 10. IMAGE INSPECTION
# --------------------------------------------------

with tab2:
    st.header("Rust and Mechanical Wear Inspection")
    st.warning(
        "Experimental visual screening only. The software estimates visible "
        "rust-like colour regions and scratch-like features. Results are not "
        "a validated measurement of material loss, wear depth or component safety."
    )

    col1, col2 = st.columns(2)
    with col1:
        specimen = st.selectbox(
            "Specimen ID", ["S01", "S02", "S03", "S04", "S05"]
        )
    with col2:
        condition = st.selectbox(
            "Inspection condition", ["Before Wear Test", "After Wear Test"]
        )

    uploaded_file = st.file_uploader(
        "Upload microscope image from HiView",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"]
    )

    current_cal = load_calibration()
    pixels_per_mm = current_cal["pixels_per_mm"]

    if pixels_per_mm:
        st.success(f"Using saved calibration: {pixels_per_mm:.3f} px/mm")
    else:
        st.warning(
            "No calibration found. Percentages can still be estimated, "
            "but mm² measurements will be unavailable."
        )

    with st.expander("Analysis settings", expanded=True):
        min_area = st.number_input(
            "Minimum feature area (pixels)", min_value=1, value=30, step=5
        )
        rust_sensitivity = st.slider(
            "Rust colour sensitivity", 0, 100, 65,
            help="Higher values include less saturated orange/brown pixels; "
                 "lower values require stronger colour saturation."
        )
        scratch_sensitivity = st.slider(
            "Scratch detection sensitivity", 0, 100, 65,
            help="Adjusts the local dark-feature response. Validate against "
                 "images with known scratches."
        )
        scratch_min_aspect = st.slider(
            "Minimum scratch elongation ratio", 1.0, 8.0, 2.0, 0.5
        )

    with st.expander("Visual condition grade thresholds", expanded=False):
        st.caption(
            "These are demonstration thresholds for image-based screening, "
            "not universal acceptance limits."
        )
        grade_a = st.number_input("Grade A maximum affected area (%)", 0.0, 100.0, 2.0, 0.5)
        grade_b = st.number_input("Grade B maximum affected area (%)", 0.0, 100.0, 5.0, 0.5)
        grade_c = st.number_input("Grade C maximum affected area (%)", 0.0, 100.0, 10.0, 0.5)
        grade_d = st.number_input("Grade D maximum affected area (%)", 0.0, 100.0, 20.0, 0.5)

    st.caption(
        "For meaningful percentages, frame the specimen surface consistently "
        "and keep the inspected surface filling the image. The current "
        "percentage denominator is the entire uploaded image, including any "
        "background visible in the frame."
    )

    if not (grade_a <= grade_b <= grade_c <= grade_d):
        st.error("Grade thresholds must be in ascending order: A ≤ B ≤ C ≤ D.")

    if uploaded_file is not None:
        try:
            pil_image = Image.open(uploaded_file).convert("RGB")
            image_rgb = np.array(pil_image)
            st.subheader("Original microscope image")
            st.image(image_rgb, use_container_width=True)

            if st.button("ANALYZE RUST AND WEAR", type="primary"):
                if not (grade_a <= grade_b <= grade_c <= grade_d):
                    st.error("Correct the grade thresholds before analysis.")
                else:
                    annotated, masks, features, metrics = analyze_surface(
                        image_rgb=image_rgb,
                        pixels_per_mm=pixels_per_mm,
                        min_area_px=min_area,
                        rust_sensitivity=rust_sensitivity,
                        scratch_sensitivity=scratch_sensitivity,
                        scratch_min_aspect=scratch_min_aspect
                    )

                    grade = grade_surface(
                        metrics["affected_percent"],
                        grade_a, grade_b, grade_c, grade_d
                    )

                    st.session_state.latest_analysis = {
                        "specimen": specimen,
                        "condition": condition,
                        "metrics": metrics,
                        "grade": grade,
                        "features": features,
                        "annotated": annotated,
                        "masks": masks,
                        "image_rgb": image_rgb
                    }

                    st.subheader("Surface condition results")
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Rust-like area", f'{metrics["rust_percent"]:.2f}%')
                    m2.metric("Scratch-like area", f'{metrics["scratch_percent"]:.2f}%')
                    m3.metric("Total affected area", f'{metrics["affected_percent"]:.2f}%')
                    m4.metric("Detected features", metrics["candidate_feature_count"])

                    m5, m6, m7 = st.columns(3)
                    m5.metric(
                        "Rust-like area",
                        f'{metrics["rust_area_mm2"]:.4f} mm²'
                        if metrics["rust_area_mm2"] is not None else "Not calibrated"
                    )
                    m6.metric(
                        "Scratch-like area",
                        f'{metrics["scratch_area_mm2"]:.4f} mm²'
                        if metrics["scratch_area_mm2"] is not None else "Not calibrated"
                    )
                    m7.metric(
                        "Total affected area",
                        f'{metrics["affected_area_mm2"]:.4f} mm²'
                        if metrics["affected_area_mm2"] is not None else "Not calibrated"
                    )

                    st.subheader("Visual condition grade")
                    st.info(f"**{grade}**")
                    st.caption(
                        "This grade describes detected image area only. "
                        "It is not a pass/fail safety certificate."
                    )

                    st.subheader("Annotated microscope image")
                    st.image(
                        annotated,
                        caption="Orange = rust-like colour regions; magenta = scratch-like candidates",
                        use_container_width=True
                    )

                    mask_col1, mask_col2, mask_col3 = st.columns(3)
                    with mask_col1:
                        st.image(masks["rust"], caption="Rust-like mask", use_container_width=True)
                    with mask_col2:
                        st.image(masks["scratch"], caption="Scratch-like mask", use_container_width=True)
                    with mask_col3:
                        st.image(masks["combined"], caption="Combined affected-area mask", use_container_width=True)

                    features_df = pd.DataFrame(features)
                    if not features_df.empty:
                        st.subheader("Individual detected features")
                        st.dataframe(features_df, use_container_width=True)
                    else:
                        st.info("No features passed the current filters.")

                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    specimen_folder = DATA_DIR / specimen
                    specimen_folder.mkdir(parents=True, exist_ok=True)

                    image_name = f"{specimen}_{condition.replace(' ', '_')}_{timestamp}.png"
                    original_path = specimen_folder / image_name
                    annotated_path = PROCESSED_DIR / f"annotated_{image_name}"
                    rust_path = PROCESSED_DIR / f"rust_mask_{image_name}"
                    scratch_path = PROCESSED_DIR / f"scratch_mask_{image_name}"

                    cv2.imwrite(str(original_path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(str(annotated_path), cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(str(rust_path), masks["rust"])
                    cv2.imwrite(str(scratch_path), masks["scratch"])

                    record = {
                        "date_time": datetime.now().isoformat(timespec="seconds"),
                        "specimen": specimen,
                        "condition": condition,
                        "image_name": image_name,
                        "image_width_px": metrics["image_width_px"],
                        "image_height_px": metrics["image_height_px"],
                        "pixels_per_mm": pixels_per_mm,
                        "rust_like_area_percent": round(metrics["rust_percent"], 4),
                        "scratch_like_area_percent": round(metrics["scratch_percent"], 4),
                        "total_affected_area_percent": round(metrics["affected_percent"], 4),
                        "rust_like_area_mm2": metrics["rust_area_mm2"],
                        "scratch_like_area_mm2": metrics["scratch_area_mm2"],
                        "total_affected_area_mm2": metrics["affected_area_mm2"],
                        "rust_feature_count": metrics["rust_feature_count"],
                        "scratch_feature_count": metrics["scratch_feature_count"],
                        "candidate_feature_count": metrics["candidate_feature_count"],
                        "visual_condition_grade": grade,
                        "minimum_feature_area_px": min_area,
                        "rust_sensitivity": rust_sensitivity,
                        "scratch_sensitivity": scratch_sensitivity,
                        "scratch_min_aspect_ratio": scratch_min_aspect,
                        "percentage_denominator": "entire uploaded image"
                    }
                    save_result(record)
                    st.success("Inspection images and result record saved.")

                    st.download_button(
                        "Download individual feature data (CSV)",
                        data=features_df.to_csv(index=False),
                        file_name=f"{specimen}_{timestamp}_features.csv",
                        mime="text/csv"
                    )
                    st.download_button(
                        "Download annotated image (PNG)",
                        data=png_bytes(annotated),
                        file_name=f"{specimen}_{timestamp}_annotated.png",
                        mime="image/png"
                    )
        except Exception as error:
            st.error(f"Could not read or analyse this image: {error}")

# --------------------------------------------------
# 11. RESULTS
# --------------------------------------------------

with tab4:
    st.header("Inspection History")
    if RESULTS_FILE.exists():
        try:
            results_df = pd.read_csv(RESULTS_FILE)
            st.dataframe(results_df, use_container_width=True)
            st.download_button(
                "Download complete inspection history",
                data=results_df.to_csv(index=False),
                file_name="AutoWear_Inspection_Results.csv",
                mime="text/csv"
            )
        except Exception as error:
            st.error(f"Could not read inspection history: {error}")
    else:
        st.info("No inspection records available yet.")

# --------------------------------------------------
# 12. BEFORE / AFTER COMPARISON
# --------------------------------------------------

with tab5:
    st.header("Before / After Surface Comparison")
    st.write(
        "This compares saved image-analysis records for the same specimen. "
        "For a meaningful comparison, use the same microscope magnification, "
        "lighting, focus, image resolution and surface region."
    )

    if RESULTS_FILE.exists():
        try:
            history = pd.read_csv(RESULTS_FILE)
            required = {
                "specimen", "condition", "rust_like_area_percent",
                "scratch_like_area_percent", "total_affected_area_percent"
            }
            if required.issubset(history.columns):
                specimen_compare = st.selectbox(
                    "Select specimen to compare",
                    ["S01", "S02", "S03", "S04", "S05"],
                    key="compare_specimen"
                )
                subset = history[history["specimen"] == specimen_compare]

                before_rows = subset[subset["condition"] == "Before Wear Test"]
                after_rows = subset[subset["condition"] == "After Wear Test"]

                if not before_rows.empty and not after_rows.empty:
                    before = before_rows.iloc[-1]
                    after = after_rows.iloc[-1]

                    st.caption(
                        "The latest saved Before and latest saved After records "
                        "are compared. Confirm they represent the same surface area."
                    )

                    compare_data = []
                    for label, column in [
                        ("Rust-like area (%)", "rust_like_area_percent"),
                        ("Scratch-like area (%)", "scratch_like_area_percent"),
                        ("Total affected area (%)", "total_affected_area_percent")
                    ]:
                        b = float(before[column])
                        a = float(after[column])
                        compare_data.append({
                            "Metric": label,
                            "Before (%)": round(b, 3),
                            "After (%)": round(a, 3),
                            "Change (percentage points)": round(a - b, 3)
                        })

                    st.dataframe(pd.DataFrame(compare_data), use_container_width=True)
                    st.info(
                        "A positive change means the detected image area increased; "
                        "it does not independently prove physical material loss."
                    )
                else:
                    st.info(
                        f"Save both 'Before Wear Test' and 'After Wear Test' "
                        f"inspection records for {specimen_compare} to compare them."
                    )
            else:
                st.info(
                    "Your results file does not yet contain the upgraded analysis "
                    "columns. Run a new inspection with this upgraded app first."
                )
        except Exception as error:
            st.error(f"Could not prepare comparison: {error}")
    else:
        st.info("No saved inspection records are available yet.")

# --------------------------------------------------
# 13. FOOTER
# --------------------------------------------------

st.divider()
st.caption(
    "AutoWear Vision | Image-based surface condition screening. "
    "Visual estimates require validation against known reference samples."
)

