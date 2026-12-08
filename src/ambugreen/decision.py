from ambugreen.schema import Lane
from ambugreen.settings import DecisionSettings

# Frame timestamps are sums of 0.1 s steps; compare durations with a tolerance.
TIME_EPS_S = 1e-6


class LaneTracker:
    """Confirm/release state of one camera lane."""

    def __init__(self, settings: DecisionSettings) -> None:
        self.settings = settings
        self.consecutive_high = 0
        self.confirmed = False
        self.confirmed_at = 0.0
        self.low_since: float | None = None
        self.cooldown_until = float("-inf")

    def update(self, now_s: float, score: float | None) -> bool:
        """Feed one frame; return whether the lane currently requests priority."""
        if score is None:
            self._reset()
        elif self.confirmed:
            self._update_confirmed(now_s, score)
        else:
            self._update_idle(now_s, score)
        return self.confirmed

    def _reset(self) -> None:
        self.consecutive_high = 0
        self.confirmed = False
        self.low_since = None

    def _update_idle(self, now_s: float, score: float) -> None:
        cooling = now_s < self.cooldown_until - TIME_EPS_S
        if cooling or score < self.settings.trigger_threshold:
            self.consecutive_high = 0
            return
        self.consecutive_high += 1
        if self.consecutive_high >= self.settings.confirm_frames:
            self.confirmed = True
            self.confirmed_at = now_s

    def _update_confirmed(self, now_s: float, score: float) -> None:
        # Scores between the two thresholds keep the lane confirmed (hysteresis).
        if score >= self.settings.release_threshold:
            self.low_since = None
            return
        if self.low_since is None:
            self.low_since = now_s
        if now_s - self.low_since >= self.settings.release_after_s - TIME_EPS_S:
            self._reset()
            self.cooldown_until = now_s + self.settings.cooldown_s


class PriorityDecider:
    """Arbitrates between lanes: the first confirmed lane keeps priority until it releases."""

    def __init__(self, settings: DecisionSettings) -> None:
        self.trackers = {lane: LaneTracker(settings) for lane in Lane}
        self.active: Lane | None = None

    def update(self, now_s: float, scores: dict[Lane, float | None]) -> Lane | None:
        requesting = [lane for lane in Lane if self.trackers[lane].update(now_s, scores.get(lane))]
        if self.active not in requesting:
            requesting.sort(key=lambda lane: self.trackers[lane].confirmed_at)
            self.active = requesting[0] if requesting else None
        return self.active
