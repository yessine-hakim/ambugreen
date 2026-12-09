// Feeds "<ms> <hex bytes>" lines from stdin to the Uno's rules and prints the lights after each.
#include <stdio.h>
#include <stdlib.h>

#include "traffic_rules.h"

int main() {
  char step[512];
  LineReader reader;
  TrafficRules rules;
  bool started = false;
  while (fgets(step, sizeof step, stdin)) {
    char* hex;
    uint32_t nowMs = static_cast<uint32_t>(strtoull(step, &hex, 10));
    if (!started) {
      rules.begin(nowMs);
      started = true;
    }
    unsigned byte;
    for (++hex; sscanf(hex, "%2x", &byte) == 1; hex += 2) {
      const char* line = reader.push(static_cast<char>(byte));
      if (line) rules.onLine(nowMs, line);
    }
    rules.update(nowMs);
    printf("%c%c\n", "RYG"[rules.light(0)], "RYG"[rules.light(1)]);
  }
}
