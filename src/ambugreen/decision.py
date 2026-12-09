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
    """Arbitrates between lanes: the first confirmed lane keeps priority until it releases.

    A lane that holds priority too long (a stuck camera) is given up until it releases.
    """

    def __init__(self, settings: DecisionSettings) -> None:
        self.settings = settings
        self.trackers = {lane: LaneTracker(settings) for lane in Lane}
        self.active: Lane | None = None
        self.active_since = 0.0
        self.exhausted: set[Lane] = set()

    def update(self, now_s: float, scores: dict[Lane, float | None]) -> Lane | None:
        confirmed = [lane for lane in Lane if self._confirmed(now_s, lane, scores.get(lane))]
        self.exhausted &= set(confirmed)
        held_s = now_s - self.active_since
        if self.active is not None and held_s >= self.settings.max_request_s - TIME_EPS_S:
            self.exhausted.add(self.active)
        requesting = [lane for lane in confirmed if lane not in self.exhausted]
        if self.active not in requesting:
            requesting.sort(key=lambda lane: self.trackers[lane].confirmed_at)
            self.active = requesting[0] if requesting else None
            # not confirmed_at: a lane that had to wait still gets its full turn
            self.active_since = now_s
        return self.active

    def _confirmed(self, now_s: float, lane: Lane, score: float | None) -> bool:
        if score is None and lane in self.exhausted:
            return True  # a lost frame is not a release: the lane stays given up
        return self.trackers[lane].update(now_s, score)
