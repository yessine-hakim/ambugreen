// The Uno's traffic rules: src/ambugreen/uno.py in C++. Change both together;
// tests/arduino compares them. No Arduino calls here, so it also compiles on a PC.
#pragma once

#include <stdint.h>
#include <string.h>

// Same values as the `uno` section of config/ambugreen.yaml (a test checks it).
const uint32_t NORMAL_GREEN_MS = 8000;
const uint32_t YELLOW_MS = 3000;
const uint32_t ALL_RED_MS = 1000;
const uint32_t MAX_PRIORITY_MS = 30000;
const uint32_t HEARTBEAT_TIMEOUT_MS = 2000;

enum Light : uint8_t { RED, YELLOW, GREEN };

// Builds lines from serial bytes.
class LineReader {
 public:
  // Returns the finished line without its '\n', or nullptr. Too long a line is dropped.
  const char* push(char c) {
    if (c == '\n') {
      buffer_[length_] = '\0';
      const bool valid = !bad_;
      length_ = 0;
      bad_ = false;
      return valid ? buffer_ : nullptr;
    }
    if (c == '\0' || length_ == MAX_LENGTH) {
      bad_ = true;
    } else {
      buffer_[length_++] = c;
    }
    return nullptr;
  }

 private:
  static const uint8_t MAX_LENGTH = 63;
  char buffer_[MAX_LENGTH + 1];
  uint8_t length_ = 0;
  bool bad_ = false;
};

class TrafficRules {
 public:
  void begin(uint32_t nowMs) { startedMs_ = nowMs; }

  void onLine(uint32_t nowMs, const char* line) {
    int8_t lane;
    if (!parse(line, lane)) return;  // a garbled line is not a heartbeat
    heard_ = true;
    heartbeatMs_ = nowMs;
    setRequest(lane);
  }

  void update(uint32_t nowMs) {
    if (!heard_ || nowMs - heartbeatMs_ >= HEARTBEAT_TIMEOUT_MS) {
      heard_ = false;  // or an old heartbeat would look recent after the clock rolls over
      setRequest(NO_LANE);
    }
    dropLostPriority(nowMs);
    // Grant before the timer: a request as an all-red ends must not green the other lane.
    grantPriority(nowMs);
    advanceTimer(nowMs);
  }

  // Lane 0 is A, lane 1 is B.
  Light light(uint8_t lane) const {
    if (lane != lane_) return RED;
    switch (phase_) {
      case NORMAL_GREEN:
      case PRIO_GREEN:
        return GREEN;
      case NORMAL_YELLOW:
      case PRIO_CLEARING:
      case PRIO_EXIT_YELLOW:
        return YELLOW;
      default:
        return RED;
    }
  }

 private:
  enum Phase : uint8_t {
    NORMAL_GREEN,
    NORMAL_YELLOW,
    NORMAL_ALL_RED,
    PRIO_CLEARING,  // this one and all below are priority phases
    PRIO_ALL_RED,
    PRIO_GREEN,
    PRIO_EXIT_YELLOW,
    PRIO_EXIT_ALL_RED
  };
  static const int8_t NO_LANE = -1;

  Phase phase_ = NORMAL_GREEN;
  int8_t lane_ = 0;
  uint32_t startedMs_ = 0;
  int8_t request_ = NO_LANE;
  int8_t prioLane_ = 0;             // lane served by the current or last priority sequence
  int8_t blockedLane_ = NO_LANE;    // capped lane, not granted again until it drops
  bool heard_ = false;
  uint32_t heartbeatMs_ = 0;

  // Accepts "HB v=<version> p=<A|B|->" with an optional '\r', like protocol.py.
  static bool parse(const char* line, int8_t& lane) {
    size_t length = strlen(line);
    if (length > 0 && line[length - 1] == '\r') length--;
    if (length < 10 || strncmp(line, "HB v=", 5) != 0) return false;
    const char* tail = line + length - 4;
    if (strncmp(tail, " p=", 3) != 0) return false;
    for (const char* c = line + 5; c < tail; c++) {
      if (*c == ' ' || (*c >= '\t' && *c <= '\r')) return false;
    }
    if (tail[3] != 'A' && tail[3] != 'B' && tail[3] != '-') return false;
    lane = tail[3] == '-' ? NO_LANE : tail[3] - 'A';
    return true;
  }

  static uint32_t duration(Phase phase) {
    switch (phase) {
      case NORMAL_GREEN:
        return NORMAL_GREEN_MS;
      case PRIO_GREEN:
        return MAX_PRIORITY_MS;
      case NORMAL_YELLOW:
      case PRIO_CLEARING:
      case PRIO_EXIT_YELLOW:
        return YELLOW_MS;
      default:
        return ALL_RED_MS;
    }
  }

  static int8_t other(int8_t lane) { return 1 - lane; }

  void setRequest(int8_t lane) {
    request_ = lane;
    if (lane != blockedLane_) blockedLane_ = NO_LANE;
  }

  void enter(Phase phase, int8_t lane, uint32_t startedMs) {
    phase_ = phase;
    lane_ = lane;
    startedMs_ = startedMs;
  }

  void dropLostPriority(uint32_t nowMs) {
    if (request_ == prioLane_) return;
    if (phase_ == PRIO_GREEN) {
      enter(PRIO_EXIT_YELLOW, lane_, nowMs);
    } else if (phase_ == PRIO_ALL_RED) {
      // all-red then green for the lane that was about to get priority
      enter(NORMAL_ALL_RED, other(prioLane_), startedMs_);
    } else if (phase_ == PRIO_CLEARING) {
      enter(NORMAL_YELLOW, lane_, startedMs_);
    }
  }

  void grantPriority(uint32_t nowMs) {
    if (request_ == NO_LANE || request_ == blockedLane_ || phase_ >= PRIO_CLEARING) return;
    prioLane_ = request_;
    if (phase_ == NORMAL_GREEN && lane_ == request_) {
      enter(PRIO_GREEN, lane_, nowMs);
    } else if (phase_ == NORMAL_GREEN) {
      enter(PRIO_CLEARING, lane_, nowMs);
    } else if (phase_ == NORMAL_ALL_RED) {
      enter(PRIO_ALL_RED, request_, startedMs_);
    } else {
      enter(PRIO_CLEARING, lane_, startedMs_);  // a running yellow keeps its start time
    }
  }

  void advanceTimer(uint32_t nowMs) {
    if (nowMs - startedMs_ < duration(phase_)) return;
    switch (phase_) {
      case NORMAL_GREEN:
        return enter(NORMAL_YELLOW, lane_, nowMs);
      case NORMAL_YELLOW:
        return enter(NORMAL_ALL_RED, lane_, nowMs);
      case PRIO_CLEARING:
        return enter(PRIO_ALL_RED, prioLane_, nowMs);
      case PRIO_ALL_RED:
        return enter(PRIO_GREEN, lane_, nowMs);
      case PRIO_GREEN:
        blockedLane_ = lane_;
        return enter(PRIO_EXIT_YELLOW, lane_, nowMs);
      case PRIO_EXIT_YELLOW:
        return enter(PRIO_EXIT_ALL_RED, lane_, nowMs);
      case NORMAL_ALL_RED:
      case PRIO_EXIT_ALL_RED:
        return enter(NORMAL_GREEN, other(lane_), nowMs);
    }
  }
};
