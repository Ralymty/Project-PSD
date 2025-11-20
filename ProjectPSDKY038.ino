// ESP32 - KY-038 simple logger (no SD / no RTC / no OLED)
// Output: one CSV line per batch, format: millis(),v0;v1;...;v999

#include <Arduino.h>

#define ANALOG_PIN 4
#define SAMPLE_RATE 2000    // Hz
#define NUM_SAMPLES 1000

const unsigned long SAMPLE_PERIOD_US = 1000000UL / SAMPLE_RATE;

int samples[NUM_SAMPLES];
int idx = 0;
unsigned long lastMicros = 0;

void setup() {
  Serial.begin(921600); // faster transfer for large batch; sesuaikan di Python
  analogReadResolution(12); // ESP32 default 12-bit (0..4095)
  // optional: attenuate jika perlu: analogSetPinAttenuation(ANALOG_PIN, ADC_11db);
  while (!Serial) { delay(5); } // wait for serial (optional)
}

void loop() {
  unsigned long now = micros();
  if (now - lastMicros >= SAMPLE_PERIOD_US) {
    lastMicros += SAMPLE_PERIOD_US; // lebih stabil daripada set lastMicros = now
    samples[idx++] = analogRead(ANALOG_PIN);

    if (idx >= NUM_SAMPLES) {
      sendBatch();
      idx = 0;
    }
  }
}

void sendBatch() {
  // Build a single CSV string per batch to minimize serial overhead
  // Format: <millis>,v0;v1;v2;...;v999
  String out = String(millis());
  out += ",";

  for (int i = 0; i < NUM_SAMPLES; ++i) {
    out += String(samples[i]);
    if (i < NUM_SAMPLES - 1) out += ";";
  }
  Serial.println(out);
}
