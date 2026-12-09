// AmbuGreen: drives the six traffic LEDs from the Pi's messages. The rules are in traffic_rules.h.
#include "traffic_rules.h"

const uint8_t PINS[2][3] = {{2, 3, 4}, {5, 6, 7}};  // lanes A and B: red, yellow, green

LineReader reader;
TrafficRules rules;

void show(uint8_t lane, Light light) {
  for (uint8_t color = 0; color < 3; color++) {
    digitalWrite(PINS[lane][color], color == light ? HIGH : LOW);
  }
}

void setup() {
  for (uint8_t lane = 0; lane < 2; lane++) {
    for (uint8_t color = 0; color < 3; color++) pinMode(PINS[lane][color], OUTPUT);
    show(lane, RED);
  }
  Serial.begin(115200);  // pi.serial_baud in config/ambugreen.yaml
  delay(1000);
  rules.begin(millis());
}

void loop() {
  while (Serial.available()) {
    const char* line = reader.push(Serial.read());
    if (line) rules.onLine(millis(), line);
  }
  rules.update(millis());
  for (uint8_t lane = 0; lane < 2; lane++) show(lane, rules.light(lane));
}
