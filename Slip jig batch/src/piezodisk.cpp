#include "piezodisk.h"

bool PiezodiskSensor::begin() {
  analogReadResolution(PIEZODISK_ADC_BITS);
  pinMode(PIEZODISK_PIN, INPUT);
  return true;
}

void PiezodiskSensor::onArm(uint32_t t0Us) {
  nextDueUs_ = t0Us;
}

void PiezodiskSensor::update(uint32_t nowUs) {
  if (!recording()) return;
  if ((int32_t)(nowUs - nextDueUs_) < 0) return;

  int16_t v = (int16_t)analogRead(PIEZODISK_PIN);
  record(nowUs, &v);

  nextDueUs_ += periodUs_;
  while ((int32_t)(nowUs - nextDueUs_) >= 0) {
    nextDueUs_ += periodUs_;
    missed_++;
  }
}

void PiezodiskSensor::printMeta(Print& out) const {
  constexpr float fullScale = (float)((1u << PIEZODISK_ADC_BITS) - 1);
  out.print(F(" rate_hz=")); out.print(PIEZODISK_SAMPLE_RATE_HZ);
  out.print(F(" adc_bits=")); out.print(PIEZODISK_ADC_BITS);
  out.print(F(" pin=")); out.print(PIEZODISK_PIN);
  out.print(F(" scale=")); out.print(PIEZODISK_VREF_V / fullScale, 10);
  out.print(F(" unit=V"));
}
