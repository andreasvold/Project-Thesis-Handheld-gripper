#pragma once
#include <Arduino.h>

// =====================================================================
//  GLOBAL
// =====================================================================
constexpr uint32_t SERIAL_BAUD = 115200;      // ignored with native USB CDC

// Samples recorded PER SENSOR in one debug capture.
constexpr uint32_t CAPTURE_SAMPLES = 10000;

// Abort a capture after this long (protects against a sensor that never delivers).
constexpr uint32_t CAPTURE_TIMEOUT_MS = 30000;

// How often the board prints a progress line while recording.
constexpr uint32_t PROGRESS_PERIOD_MS = 1000;

// =====================================================================
//  SENSOR SELECTION
//  false = the sensor is not created: no bus traffic, no RAM reserved.
// =====================================================================
constexpr bool ENABLE_ACCEL = false;
constexpr bool ENABLE_PIEZO = false;
constexpr bool ENABLE_PIEZODISK = true;
constexpr bool ENABLE_CAPACITANCE = false;
constexpr bool ENABLE_ARUCO = true;

// =====================================================================
//  PINS (ESP32-C6)
// =====================================================================
constexpr uint8_t PIN_SDA   = 4;
constexpr uint8_t PIN_SCL   = 5;
constexpr uint8_t PIEZO_PIN = 1;              // ADC1 channel (C6: GPIO0-GPIO6)
constexpr uint8_t PIEZODISK_PIN = PIEZO_PIN;  // Receiver ADC input (same pin as piezo by default)
constexpr uint8_t CAPACITANCE_RESET_PIN = 7;
constexpr uint8_t CAPACITANCE_CS_PIN = 10;
constexpr uint8_t CAPACITANCE_CREF_PIN = 11;
constexpr uint8_t CAPACITANCE_ADC_PIN = 2;    // ADC1 channel (C6: GPIO0-GPIO6)

// Receive phone data through the board's COM (USB-UART) port, while native USB
// remains available for PC commands and capture output.
constexpr bool ARUCO_USE_UART0 = true;
// Set ARUCO_RX_PIN >= 0 to use UART1 pins instead of UART0 or native USB.
constexpr int8_t ARUCO_RX_PIN = -1;
constexpr int8_t ARUCO_TX_PIN = 16;
constexpr uint32_t ARUCO_BAUD = 115200;

// =====================================================================
//  I2C / ACCELEROMETER (MMA8452Q or MMA8451Q, auto-detected)
// =====================================================================
constexpr uint32_t I2C_CLOCK_HZ   = 400000;
constexpr uint8_t  ACCEL_I2C_ADDR = 0x1D;    // 0x1C if SA0 is grounded

enum class AccelOdr : uint8_t {
  Hz800 = 0, Hz400, Hz200, Hz100, Hz50, Hz12_5, Hz6_25, Hz1_56
};
constexpr AccelOdr ACCEL_ODR = AccelOdr::Hz400;

enum class AccelRange : uint8_t { G2 = 0, G4 = 1, G8 = 2 };
constexpr AccelRange ACCEL_RANGE = AccelRange::G2;

constexpr bool ACCEL_HIGH_PASS = true;

// =====================================================================
//  PIEZO (ADC)
// =====================================================================
constexpr uint32_t PIEZO_SAMPLE_RATE_HZ = 2000;
constexpr uint8_t  PIEZO_ADC_BITS       = 12;
constexpr float    PIEZO_VREF_V         = 3.3f;

// =====================================================================
//  PIEZODISK RECEIVER (ADC)
// =====================================================================
constexpr uint32_t PIEZODISK_SAMPLE_RATE_HZ = 2000;
constexpr uint8_t  PIEZODISK_ADC_BITS       = 12;
constexpr float    PIEZODISK_VREF_V         = 3.3f;

// =====================================================================
//  CAPACITANCE SENSOR (CHARGE AMPLIFIER)
// =====================================================================
constexpr uint32_t CAPACITANCE_SAMPLE_RATE_HZ = 3000;
constexpr uint8_t CAPACITANCE_RESET_US = 5;
constexpr uint8_t CAPACITANCE_SETTLE_US = 5;
constexpr uint8_t CAPACITANCE_ADC_BITS = 12;

enum class CapacitanceFilterType : uint8_t {
  Butterworth,
  ChebyshevI
};

constexpr bool CAPACITANCE_BANDPASS_ENABLED = false;
constexpr CapacitanceFilterType CAPACITANCE_FILTER_TYPE =
    CapacitanceFilterType::Butterworth;
constexpr float CAPACITANCE_FILTER_LOW_HZ = 100.0f;
constexpr float CAPACITANCE_FILTER_HIGH_HZ = 200.0f;
constexpr uint8_t CAPACITANCE_FILTER_ORDER = 2;
constexpr float CAPACITANCE_CHEBYSHEV_RIPPLE_DB = 1.0f;

static_assert(CAPACITANCE_FILTER_LOW_HZ > 0.0f, "Band-pass low cutoff must be positive");
static_assert(CAPACITANCE_FILTER_LOW_HZ < CAPACITANCE_FILTER_HIGH_HZ,
              "Band-pass low cutoff must be below its high cutoff");
static_assert(CAPACITANCE_FILTER_HIGH_HZ < CAPACITANCE_SAMPLE_RATE_HZ / 2.0f,
              "Band-pass cutoffs must be below the Nyquist frequency");
static_assert(CAPACITANCE_FILTER_ORDER == 2,
              "The capacitance filter currently supports order 2 only");