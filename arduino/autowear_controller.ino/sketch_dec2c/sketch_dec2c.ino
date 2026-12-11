
/*
  PROJECT: AutoWear Vision
  APPLICATION: Automated Surface Inspection of
               Tribological Test Specimens

  CONTROLLER: Arduino Uno R3
  DRIVER: DRV8825
  MOTOR: NEMA 17 - 1.8 degree
  LIMIT SWITCH: KW10-Z1P

  FIVE POSITION ROTARY DISC

  Commands:
    HOME       - Find home position
    NEXT       - Move to next specimen
    GOTO 0     - Move to position 0
    GOTO 1     - Move to position 1
    GOTO 2     - Move to position 2
    GOTO 3     - Move to position 3
    GOTO 4     - Move to position 4
    JOG+       - Manual movement forward
    JOG-       - Manual movement backward
    STATUS     - Check system status
    STOP       - Interrupt current movement

  NOTE:
    STOP is a software stop, NOT an emergency stop.
    Keep a physical motor power cutoff accessible.
*/

// ==================================================
// 1. PIN CONFIGURATION
// ==================================================

const byte STEP_PIN  = 2;
const byte DIR_PIN   = 3;
const byte EN_PIN    = 4;
const byte LIMIT_PIN = 9;

// ==================================================
// 2. MOTOR CONFIGURATION
// ==================================================

const int MOTOR_STEPS_PER_REV = 200;

// Five specimen positions
const int SLOT_COUNT = 5;

// Full-step movement:
// 360 degrees / 5 positions = 72 degrees
// 72 / 1.8 degrees = 40 steps

const int STEPS_PER_SLOT = 40;

// Manual jog distance
const int JOG_STEPS = 10;

// ==================================================
// 3. DIRECTION CONFIGURATION
// ==================================================

// These are initial settings.
// You may need to reverse them after testing.

const bool POSITIVE_DIR = HIGH;
const bool HOMING_DIR   = HIGH;

// ==================================================
// 4. SPEED CONFIGURATION
// ==================================================

// Larger delay = slower movement

const unsigned int STEP_DELAY_US = 1200;

const unsigned int HOMING_DELAY_US = 2500;

// ==================================================
// 5. HOMING CONFIGURATION
// ==================================================

const int MAX_HOME_STEPS = 240;

const int HOME_BACKOFF_STEPS = 8;

const int MAX_REAPPROACH_STEPS = 30;

const int INITIAL_RELEASE_STEPS = 12;

// ==================================================
// 6. SYSTEM VARIABLES
// ==================================================

bool homed = false;

bool stopRequested = false;

int currentSlot = -1;

// ==================================================
// 7. SERIAL INPUT VARIABLES
// ==================================================

char commandBuffer[40];

byte commandIndex = 0;

// ==================================================
// 8. BASIC FUNCTIONS
// ==================================================

void enableMotor() {
  // DRV8825 ENABLE is active LOW
  digitalWrite(EN_PIN, LOW);
}

void disableMotor() {
  digitalWrite(EN_PIN, HIGH);
}

bool limitPressed() {

  // INPUT_PULLUP:
  // HIGH = released
  // LOW  = pressed

  return digitalRead(LIMIT_PIN) == LOW;
}

void setDirection(bool direction) {
  digitalWrite(DIR_PIN, direction);
}

void pulseStep() {

  digitalWrite(STEP_PIN, HIGH);

  delayMicroseconds(5);

  digitalWrite(STEP_PIN, LOW);
}

// ==================================================
// 9. STOP COMMAND DETECTION DURING MOVEMENT
// ==================================================

void checkStopCommand() {

  while (Serial.available() > 0) {

    char incoming = Serial.read();

    if (incoming == '\r') {
      continue;
    }

    if (incoming == '\n') {

      commandBuffer[commandIndex] = '\0';

      // Only STOP is accepted during a movement.
      if (strcmp(commandBuffer, "STOP") == 0) {
        stopRequested = true;
      }

      commandIndex = 0;
    }

    else {

      if (commandIndex < sizeof(commandBuffer) - 1) {

        commandBuffer[commandIndex++] = incoming;

      } else {

        commandIndex = 0;
      }
    }
  }
}

// ==================================================
// 10. MOTOR MOVEMENT FUNCTION
// ==================================================

bool moveSteps(
  long numberOfSteps,
  bool direction,
  unsigned int stepDelay
) {

  if (numberOfSteps <= 0) {
    return true;
  }

  setDirection(direction);

  delayMicroseconds(10);

  for (long i = 0; i < numberOfSteps; i++) {

    // Check for STOP before every step.
    checkStopCommand();

    if (stopRequested) {

      homed = false;
      currentSlot = -1;

      return false;
    }

    pulseStep();

    delayMicroseconds(stepDelay);
  }

  return true;
}

// ==================================================
// 11. LIMIT SWITCH RELEASE CHECK
// ==================================================

bool waitForLimitRelease(
  int stepsToMove,
  bool direction
) {

  for (int i = 0; i < stepsToMove; i++) {

    if (limitPressed()) {
      // Still pressed; continue moving away.
    }

    else {
      return true;
    }

    if (!moveSteps(1, direction, HOMING_DELAY_US)) {
      return false;
    }
  }

  return !limitPressed();
}

// ==================================================
// 12. HOMING FUNCTION
// ==================================================

bool homeMotor() {

  homed = false;
  currentSlot = -1;
  stopRequested = false;

  Serial.println("HOMING_STARTED");

  enableMotor();

  bool awayDirection = !HOMING_DIR;

  // ----------------------------------------------
  // STEP A: If switch is already pressed,
  // move away to release it.
  // ----------------------------------------------

  if (limitPressed()) {

    Serial.println("SWITCH_ALREADY_PRESSED");

    if (!waitForLimitRelease(
          INITIAL_RELEASE_STEPS,
          awayDirection
        )) {

      Serial.println("ERROR_SWITCH_NOT_RELEASED");

      return false;
    }
  }

  // ----------------------------------------------
  // STEP B: Search for the limit switch.
  // ----------------------------------------------

  setDirection(HOMING_DIR);

  bool switchFound = false;

  for (int i = 0; i < MAX_HOME_STEPS; i++) {

    checkStopCommand();

    if (stopRequested) {

      homed = false;

      Serial.println("STOP_REQUESTED");

      return false;
    }

    if (limitPressed()) {

      switchFound = true;

      break;
    }

    pulseStep();

    delayMicroseconds(HOMING_DELAY_US);
  }

  if (!switchFound && limitPressed()) {
    switchFound = true;
  }

  if (!switchFound) {

    Serial.println("ERROR_HOME_TIMEOUT");

    homed = false;

    return false;
  }

  Serial.println("HOME_SWITCH_FOUND");

  // ----------------------------------------------
  // STEP C: Back away from the switch.
  // ----------------------------------------------

  if (!moveSteps(
        HOME_BACKOFF_STEPS,
        awayDirection,
        HOMING_DELAY_US
      )) {

    Serial.println("STOP_REQUESTED");

    return false;
  }

  if (limitPressed()) {

    Serial.println("ERROR_SWITCH_NOT_RELEASED");

    homed = false;

    return false;
  }

  // ----------------------------------------------
  // STEP D: Slowly approach the switch again.
  // This improves repeatability of homing.
  // ----------------------------------------------

  setDirection(HOMING_DIR);

  switchFound = false;

  for (int i = 0; i < MAX_REAPPROACH_STEPS; i++) {

    checkStopCommand();

    if (stopRequested) {

      homed = false;

      Serial.println("STOP_REQUESTED");

      return false;
    }

    if (limitPressed()) {

      switchFound = true;

      break;
    }

    pulseStep();

    delayMicroseconds(HOMING_DELAY_US);
  }

  if (!switchFound && limitPressed()) {
    switchFound = true;
  }

  if (!switchFound) {

    Serial.println("ERROR_REAPPROACH_FAILED");

    homed = false;

    return false;
  }

  // ----------------------------------------------
  // STEP E: Final backoff.
  // The released position becomes slot 0.
  // ----------------------------------------------

  if (!moveSteps(
        HOME_BACKOFF_STEPS,
        awayDirection,
        HOMING_DELAY_US
      )) {

    Serial.println("STOP_REQUESTED");

    return false;
  }

  if (limitPressed()) {

    Serial.println("ERROR_FINAL_BACKOFF");

    homed = false;

    return false;
  }

  // ----------------------------------------------
  // HOMING COMPLETE
  // ----------------------------------------------

  currentSlot = 0;

  homed = true;

  stopRequested = false;

  Serial.println("HOME_OK");

  Serial.println("CURRENT_SLOT=0");

  return true;
}

// ==================================================
// 13. NEXT SPECIMEN FUNCTION
// ==================================================

bool nextSlot() {

  if (!homed) {

    Serial.println("ERROR_NOT_HOMED");

    return false;
  }

  enableMotor();

  bool success = moveSteps(
    STEPS_PER_SLOT,
    POSITIVE_DIR,
    STEP_DELAY_US
  );

  if (!success) {

    homed = false;
    currentSlot = -1;

    Serial.println("STOP_REQUESTED");

    return false;
  }

  currentSlot++;

  if (currentSlot >= SLOT_COUNT) {
    currentSlot = 0;
  }

  Serial.print("CURRENT_SLOT=");
  Serial.println(currentSlot);

  return true;
}

// ==================================================
// 14. GOTO SPECIFIC SLOT
// ==================================================

bool goToSlot(int target) {

  if (!homed) {

    Serial.println("ERROR_NOT_HOMED");

    return false;
  }

  if (target < 0 || target >= SLOT_COUNT) {

    Serial.println("ERROR_INVALID_SLOT");

    return false;
  }

  int distance =
    (target - currentSlot + SLOT_COUNT)
    % SLOT_COUNT;

  for (int i = 0; i < distance; i++) {

    if (!nextSlot()) {
      return false;
    }
  }

  Serial.println("GOTO_DONE");

  return true;
}

// ==================================================
// 15. MANUAL JOG FUNCTION
// ==================================================

void jogMotor(bool direction) {

  enableMotor();

  // Manual movement makes the tracked slot
  // position uncertain. Home again afterwards.

  homed = false;
  currentSlot = -1;

  bool success = moveSteps(
    JOG_STEPS,
    direction,
    STEP_DELAY_US
  );

  if (success) {

    Serial.println("JOG_DONE");

  } else {

    Serial.println("STOP_REQUESTED");
  }
}

// ==================================================
// 16. STATUS FUNCTION
// ==================================================

void printStatus() {

  Serial.print("HOMED=");
  Serial.println(homed ? 1 : 0);

  Serial.print("CURRENT_SLOT=");
  Serial.println(currentSlot);

  Serial.print("LIMIT=");
  Serial.println(limitPressed() ? 1 : 0);
}

// ==================================================
// 17. COMMAND PROCESSING
// ==================================================

void processCommand(char *command) {

  // Convert command to uppercase.
  for (byte i = 0; command[i] != '\0'; i++) {
    command[i] = toupper(command[i]);
  }

  // ----------------------------------------------
  // STATUS
  // ----------------------------------------------

  if (strcmp(command, "STATUS") == 0) {

    printStatus();
  }

  // ----------------------------------------------
  // HOME
  // ----------------------------------------------

  else if (strcmp(command, "HOME") == 0) {

    homeMotor();
  }

  // ----------------------------------------------
  // NEXT
  // ----------------------------------------------

  else if (strcmp(command, "NEXT") == 0) {

    nextSlot();
  }

  // ----------------------------------------------
  // GOTO
  // ----------------------------------------------

  else if (strncmp(command, "GOTO ", 5) == 0) {

    int target = atoi(command + 5);

    goToSlot(target);
  }

  // ----------------------------------------------
  // JOG+
  // ----------------------------------------------

  else if (strcmp(command, "JOG+") == 0) {

    jogMotor(POSITIVE_DIR);
  }

  // ----------------------------------------------
  // JOG-
  // ----------------------------------------------

  else if (strcmp(command, "JOG-") == 0) {

    jogMotor(!POSITIVE_DIR);
  }

  // ----------------------------------------------
  // STOP
  // ----------------------------------------------

  else if (strcmp(command, "STOP") == 0) {

    stopRequested = true;

    homed = false;
    currentSlot = -1;

    Serial.println("STOP_REQUESTED");
  }

  // ----------------------------------------------
  // UNKNOWN COMMAND
  // ----------------------------------------------

  else if (strlen(command) > 0) {

    Serial.println("ERROR_UNKNOWN_COMMAND");
  }
}

// ==================================================
// 18. SERIAL COMMAND READER
// ==================================================

void readSerialCommands() {

  while (Serial.available() > 0) {

    char incoming = Serial.read();

    if (incoming == '\r') {
      continue;
    }

    if (incoming == '\n') {

      commandBuffer[commandIndex] = '\0';

      processCommand(commandBuffer);

      commandIndex = 0;
    }

    else {

      if (commandIndex < sizeof(commandBuffer) - 1) {

        commandBuffer[commandIndex++] = incoming;

      } else {

        commandIndex = 0;

        Serial.println("ERROR_COMMAND_TOO_LONG");
      }
    }
  }
}

// ==================================================
// 19. SETUP
// ==================================================

void setup() {

  pinMode(STEP_PIN, OUTPUT);

  pinMode(DIR_PIN, OUTPUT);

  pinMode(EN_PIN, OUTPUT);

  pinMode(LIMIT_PIN, INPUT_PULLUP);

  digitalWrite(STEP_PIN, LOW);

  digitalWrite(DIR_PIN, LOW);

  // Keep motor driver disabled at startup.
  disableMotor();

  Serial.begin(115200);

  delay(500);

  Serial.println();
  Serial.println("AUTOWEAR_VISION_READY");

  Serial.println("CONTROLLER=ARDUINO_UNO");

  Serial.println("MOTOR=NEMA17");

  Serial.println("DRIVER=DRV8825");

  Serial.println("SLOT_COUNT=5");

  Serial.println("STEPS_PER_SLOT=40");

  Serial.println("SEND_HOME_TO_START");
}

// ==================================================
// 20. MAIN LOOP
// ==================================================

void loop() {

  readSerialCommands();
}
