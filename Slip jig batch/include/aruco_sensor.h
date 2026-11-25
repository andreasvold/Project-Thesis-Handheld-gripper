#pragma once
#include <Arduino.h>
#include <stdlib.h>
#include <string.h>
#include "config.h"
#include "sensor.h"

class ArucoSensor : public Sensor {
 public:
  struct Sample {
    uint32_t t_ms;
    float dx;
    float dy;
    float dtheta;
    uint16_t lat_ms;
    bool valid;
  };

  explicit ArucoSensor(uint32_t capacity = CAPTURE_SAMPLES)
      : Sensor("aruco"),
        capacity_(capacity),
        count_(0),
        head_(0),
        capturing_(false),
        t0_ms_(0),
        t0_us_(0),
        samples_(nullptr),
        line_len_(0) {
    line_buf_[0] = '\0';
  }

  ~ArucoSensor() override {
    free(samples_);
    samples_ = nullptr;
  }

  bool begin() override {
    if (!samples_ && capacity_ > 0) {
      samples_ = static_cast<Sample*>(calloc(capacity_, sizeof(Sample)));
      if (!samples_) {
        return false;
      }
    }

    line_len_ = 0;
    line_buf_[0] = '\0';

    if (ARUCO_USE_UART0) {
      Serial0.begin(ARUCO_BAUD);
    } else if (ARUCO_RX_PIN >= 0) {
      int8_t tx_pin = (ARUCO_TX_PIN >= 0) ? ARUCO_TX_PIN : -1;
      Serial1.begin(ARUCO_BAUD, SERIAL_8N1, ARUCO_RX_PIN, tx_pin);
    }
#if defined(USBSerial)
    else if (!ARUCO_USE_UART0 && ARUCO_RX_PIN < 0) {
      USBSerial.begin(ARUCO_BAUD);
    }
#endif

    return true;
  }

  void arm(uint32_t t0Us) override {
    t0_us_ = t0Us;
    t0_ms_ = millis();
    count_ = 0;
    head_ = 0;
    line_len_ = 0;
    line_buf_[0] = '\0';
    capturing_ = true;
  }

  void update(uint32_t nowUs) override {
    (void)nowUs;
    if (ARUCO_USE_UART0) {
      readStream(Serial0);
    } else if (ARUCO_RX_PIN >= 0) {
      readStream(Serial1);
    }
#if defined(USBSerial)
    else if (!ARUCO_USE_UART0 && ARUCO_RX_PIN < 0) {
      readStream(USBSerial);
    }
#endif

    if (!ARUCO_USE_UART0 && ARUCO_RX_PIN < 0) {
      readStream(Serial);
    }
  }

  void printInfo(Print& out) const override {
    out.print(F("aruco rx="));
    if (ARUCO_USE_UART0) {
      out.print(F("UART0"));
    } else {
      out.print(static_cast<int>(ARUCO_RX_PIN));
    }
    out.print(F(" tx="));
    out.print(static_cast<int>(ARUCO_TX_PIN));
    out.print(F(" baud="));
    out.print(ARUCO_BAUD);
    out.print(F(" count="));
    out.println(count_);
  }

  void dump(Print& out) const override {
    out.println(F("#SENSOR aruco"));
    out.println(F("t_ms,dx,dy,dtheta,lat_ms"));
    for (uint32_t i = 0; i < count_; ++i) {
      Sample s;
      if (getSample(i, s) && s.valid) {
        out.print(s.t_ms);
        out.print(',');
        out.print(s.dx, 6);
        out.print(',');
        out.print(s.dy, 6);
        out.print(',');
        out.print(s.dtheta, 6);
        out.print(',');
        out.println(s.lat_ms);
      }
    }
    out.println(F("#END"));
  }

  void startCapture(uint32_t t0_ms) {
    t0_ms_ = t0_ms;
    t0_us_ = t0_ms * 1000UL;
    count_ = 0;
    head_ = 0;
    line_len_ = 0;
    line_buf_[0] = '\0';
    capturing_ = true;
  }

  void stopCapture() {
    capturing_ = false;
  }

  bool isCapturing() const {
    return capturing_;
  }

  bool captureDone() const {
    return false;
  }

  uint32_t count() const {
    return count_;
  }

  bool ingestLine(const char* line, uint32_t timestamp_us = 0) {
    if (!line) return false;
    return parseAndStore(line, timestamp_us);
  }

  bool ingestLine(const String& line, uint32_t timestamp_us = 0) {
    return ingestLine(line.c_str(), timestamp_us);
  }

  bool getSample(uint32_t index, Sample& out) const {
    if (index >= count_ || !samples_ || capacity_ == 0) {
      return false;
    }
    uint32_t start = (count_ == capacity_) ? head_ : 0;
    uint32_t idx = (start + index) % capacity_;
    out = samples_[idx];
    return true;
  }

 private:
  static constexpr size_t kMaxLineLen = 160;

  uint32_t capacity_;
  uint32_t count_;
  uint32_t head_;
  bool capturing_;
  uint32_t t0_ms_;
  uint32_t t0_us_;
  Sample* samples_;
  char line_buf_[kMaxLineLen];
  size_t line_len_;

  static bool parseLatency(const char* text, unsigned long& latencyMs) {
    char* end = nullptr;
    float value = strtof(text, &end);
    if (end == text || *end != '\0' || !(value >= 0.0f && value <= 65535.0f)) {
      return false;
    }
    latencyMs = static_cast<unsigned long>(value + 0.5f);
    return true;
  }

  void readStream(Stream& stream) {
    int budget = 256;
    while (budget-- > 0 && stream.available() > 0) {
      int c = stream.read();
      if (c < 0) break;
      char ch = static_cast<char>(c);
      if (ch == '\r') continue;
      if (ch == '\n') {
        line_buf_[line_len_] = '\0';
        if (line_len_ > 0) {
          parseAndStore(line_buf_, micros());
        }
        line_len_ = 0;
        line_buf_[0] = '\0';
      } else if (line_len_ + 1 < kMaxLineLen) {
        line_buf_[line_len_++] = ch;
      } else {
        line_len_ = 0;
        line_buf_[0] = '\0';
      }
    }
  }

  static bool verifyChecksum(const char* body, size_t body_len, const char* hex_csum) {
    if (!body || !hex_csum || hex_csum[0] == '\0') return false;
    uint8_t xsum = 0;
    for (size_t i = 0; i < body_len; ++i) {
      xsum ^= static_cast<uint8_t>(body[i]);
    }
    char* endptr = nullptr;
    unsigned long parsed = strtoul(hex_csum, &endptr, 16);
    if (endptr == hex_csum || *endptr != '\0') return false;
    return (static_cast<uint8_t>(parsed) == xsum);
  }

  bool parseAndStore(const char* raw_line, uint32_t timestamp_us = 0) {
    // Supports both:
    //   $DLT,<delta_mm>,<lat_ms>*<XX>                 (2 fields: DELTA_ONLY)
    //   $DLT,<dx>,<dy>,<dtheta>,<lat_ms>*<XX>         (4 fields: full delta)
    const char* dollar = strstr(raw_line, "$DLT,");
    if (!dollar) return false;

    const char* payload_start = dollar + 5;
    const char* star = strchr(payload_start, '*');
    if (!star) return false;

    size_t payload_len = static_cast<size_t>(star - payload_start);
    if (payload_len == 0 || payload_len >= 120) return false;

    char payload[120];
    memcpy(payload, payload_start, payload_len);
    payload[payload_len] = '\0';

    const char* csum_str = star + 1;
    const size_t checksum_len = static_cast<size_t>(star - (dollar + 1));
    if (!verifyChecksum(dollar + 1, checksum_len, csum_str)) {
      return false;
    }

    // Split payload on commas (up to 4 tokens)
    char* tokens[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t num_tokens = 0;
    tokens[num_tokens++] = payload;

    for (char* p = payload; *p != '\0'; ++p) {
      if (*p == ',') {
        if (num_tokens >= 4) return false;
        *p = '\0';
        tokens[num_tokens++] = p + 1;
      }
    }

    float dx = 0.0f;
    float dy = 0.0f;
    float dtheta = 0.0f;
    unsigned long lat_ul = 0;

    if (num_tokens == 2) {
      // DELTA_ONLY format: <delta_mm>,<lat_ms>
      if (*tokens[0] == '\0' || *tokens[1] == '\0') return false;

      char* end_dx = nullptr;
      dx = strtof(tokens[0], &end_dx);
      bool valid_latency = parseLatency(tokens[1], lat_ul);

      if (*end_dx != '\0' || !valid_latency) return false;
    } else if (num_tokens == 4) {
      // Full format: <dx>,<dy>,<dtheta>,<lat_ms>
      if (*tokens[0] == '\0' || *tokens[1] == '\0' ||
          *tokens[2] == '\0' || *tokens[3] == '\0') {
        return false;
      }

      char* end1 = nullptr;
      char* end2 = nullptr;
      char* end3 = nullptr;
      bool valid_latency = parseLatency(tokens[3], lat_ul);

      dx = strtof(tokens[0], &end1);
      dy = strtof(tokens[1], &end2);
      dtheta = strtof(tokens[2], &end3);

      if (*end1 != '\0' || *end2 != '\0' || *end3 != '\0' || !valid_latency) {
        return false;
      }
    } else {
      return false;
    }

    if (!capturing_ || !samples_ || capacity_ == 0) {
      return true;
    }

    uint32_t now_ms = (timestamp_us > 0) ? (timestamp_us / 1000UL) : millis();
    uint32_t exposure_ms =
        (now_ms >= lat_ul) ? (now_ms - static_cast<uint32_t>(lat_ul)) : 0;
    uint32_t rel_ms = (exposure_ms >= t0_ms_) ? (exposure_ms - t0_ms_) : 0;

    Sample s;
    s.t_ms = rel_ms;
    s.dx = dx;
    s.dy = dy;
    s.dtheta = dtheta;
    s.lat_ms = static_cast<uint16_t>(lat_ul > 65535UL ? 65535UL : lat_ul);
    s.valid = true;

    samples_[head_] = s;
    head_ = (head_ + 1) % capacity_;
    if (count_ < capacity_) {
      ++count_;
    }
    return true;
  }
};