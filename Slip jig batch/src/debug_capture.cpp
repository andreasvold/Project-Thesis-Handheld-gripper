#include "debug_capture.h"
#include "aruco_sensor.h"

extern ArucoSensor* g_arucoSensor;

// ---------------------------------------------------------------------
// Non-blocking line reader. Returns true once a complete, non-empty line
// has arrived (trimmed). Call it as often as needed.
// ---------------------------------------------------------------------
bool pollLine(String& line) {
  static String buf;
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c != '\n' && c != '\r') {
      buf += c;
      continue;
    }
    String complete = buf;
    buf = "";
    complete.trim();
    if (complete.length() > 0) {
      line = complete;
      return true;
    }
  }
  return false;
}

// ---------------------------------------------------------------------
static void printProgress(Sensor* const* sensors, uint8_t count, uint32_t elapsedMs) {
  Serial.print(F("#PROGRESS elapsed_ms="));
  Serial.print(elapsedMs);
  for (uint8_t i = 0; i < count; i++) {
    Serial.print(' ');
    Serial.print(sensors[i]->name());
    Serial.print('=');
    Serial.print(sensors[i]->count());
  }
  Serial.println();
}

void runDebugCapture(Sensor* const* sensors, uint8_t count) {
  if (count == 0) {
    Serial.println(F("#CAPTURE_ERROR no sensors enabled"));
    return;
  }

  String line;

  // ---- 1. ARM: nothing is sampled yet. Wait for "go". ----
  Serial.print(F("#ARMED samples_per_sensor="));
  Serial.println(CAPTURE_SAMPLES);
  Serial.println(F("#ARMED send 'go' to start, 'abort' to cancel"));

  for (;;) {
    if (pollLine(line)) {
      if (line == "go") break;
      if (line == "abort") {
        Serial.println(F("#CAPTURE_ABORTED"));
        return;
      }
    }
  }

  // ---- 2. START: this is t = 0 for every sensor. ----
  const uint32_t t0 = micros();
  const uint32_t startMs = millis();
  for (uint8_t i = 0; i < count; i++) sensors[i]->arm(t0);
  Serial.print(F("#RECORDING_START t_ms="));
  Serial.println(startMs);

  // ---- 3. RECORD until hardware buffers are full, "stop", or timeout. ----
  const char* reason = "full";
  uint32_t lastProgressMs = startMs;
  for (;;) {
    bool allHardwareDone = true;
    bool hasHardwareSensor = false;

    for (uint8_t i = 0; i < count; i++) {
      Sensor* s = sensors[i];
      if (!s->captureDone()) {
        s->update(micros());
      }
      // Don't block capture completion waiting for the 120 Hz async ArUco stream
      // when faster hardware sensors (e.g. 3 kHz capacitance) are active.
      if (s != g_arucoSensor) {
        hasHardwareSensor = true;
        if (!s->captureDone()) {
          allHardwareDone = false;
        }
      }
    }

    if (hasHardwareSensor && allHardwareDone) break;
    if (!hasHardwareSensor && g_arucoSensor && g_arucoSensor->captureDone()) break;

    if (pollLine(line)) {
      if (line == "stop") {
        reason = "stop";
        break;
      } else if (g_arucoSensor && line.startsWith("$DLT,")) {
        g_arucoSensor->ingestLine(line, micros());
      }
    }

    const uint32_t nowMs = millis();
    if (nowMs - startMs > CAPTURE_TIMEOUT_MS) {
      reason = "timeout";
      break;
    }
    if (nowMs - lastProgressMs >= PROGRESS_PERIOD_MS) {
      lastProgressMs = nowMs;
      printProgress(sensors, count, nowMs - startMs);
    }
  }

  const uint32_t elapsedMs = millis() - startMs;
  Serial.print(F("#RECORDING_END reason="));
  Serial.print(reason);
  Serial.print(F(" elapsed_ms="));
  Serial.println(elapsedMs);

  // ---- 4. DUMP: recorded data is sent only after recording ends. ----
  Serial.println(F("#DUMP_BEGIN"));
  for (uint8_t i = 0; i < count; i++) sensors[i]->dump(Serial);
  Serial.println(F("#CAPTURE_END"));
}