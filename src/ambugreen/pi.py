"""The Raspberry Pi program: cameras -> model -> decision -> Uno. Run: python -m ambugreen.pi"""

import logging
from time import monotonic, sleep

from PIL import Image

from ambugreen.camera import Camera
from ambugreen.classifier import TfliteClassifier
from ambugreen.decision import PriorityDecider
from ambugreen.protocol import encode_message
from ambugreen.schema import Lane, PiMessage
from ambugreen.serial_link import SerialLink
from ambugreen.settings import Settings, get_settings, project_root

REPORT_EVERY_S = 10
TIME_EPS_S = 1e-6

log = logging.getLogger(__name__)


class PiLoop:
    def __init__(
        self,
        settings: Settings,
        cameras: dict[Lane, Camera],
        classifier: TfliteClassifier,
        link: SerialLink,
    ) -> None:
        self.settings = settings.pi
        self.cameras = cameras
        self.classifier = classifier
        self.link = link
        self.decider = PriorityDecider(settings.decision)
        self.decided_on: dict[Lane, Image.Image | None] = {}  # pictures of the last decision
        self.scores: dict[Lane, float | None] = {}
        self.decisions = 0
        self.priority: Lane | None = None
        self.next_message_s = float("-inf")

    def tick(self, now_s: float) -> Lane | None:
        """Decide if there are new pictures, send a message if one is due, return the priority."""
        max_age_s = self.settings.frame_max_age_s
        pictures = {lane: cam.latest(now_s, max_age_s) for lane, cam in self.cameras.items()}
        if not self._any_repeated(pictures):
            self._decide(now_s, pictures)
        if now_s >= self.next_message_s - TIME_EPS_S:
            self.link.send(now_s, encode_message(PiMessage(self.classifier.version, self.priority)))
            self._schedule_message(now_s)
        return self.priority

    def _any_repeated(self, pictures: dict[Lane, Image.Image | None]) -> bool:
        # Scoring a picture twice would let one misread picture confirm an ambulance.
        return any(
            picture is not None and picture is self.decided_on.get(lane)
            for lane, picture in pictures.items()
        )

    def _decide(self, now_s: float, pictures: dict[Lane, Image.Image | None]) -> None:
        self.decided_on = pictures
        self.scores = {
            lane: None if picture is None else self.classifier.score(picture)
            for lane, picture in pictures.items()
        }
        self.decisions += 1
        priority = self.decider.update(now_s, self.scores)
        if priority is not self.priority:
            log.info("priority: %s", priority or "none")
        self.priority = priority

    def _schedule_message(self, now_s: float) -> None:
        period_s = self.settings.heartbeat_period_s
        on_time_s = self.next_message_s + period_s
        self.next_message_s = on_time_s if on_time_s > now_s else now_s + period_s


def report(loop: PiLoop, decisions: int) -> None:
    scores = ", ".join(
        f"{lane} {'lost' if score is None else format(score, '.2f')}"
        for lane, score in loop.scores.items()
    )
    log.info("%.1f decisions per second, scores: %s", decisions / REPORT_EVERY_S, scores)


def run(loop: PiLoop, period_s: float) -> None:
    next_report_s, reported = monotonic() + REPORT_EVERY_S, 0
    while True:
        started_s = monotonic()
        loop.tick(started_s)
        if started_s >= next_report_s:
            report(loop, loop.decisions - reported)
            next_report_s, reported = started_s + REPORT_EVERY_S, loop.decisions
        sleep(max(0.0, started_s + period_s - monotonic()))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = get_settings()
    pi = settings.pi
    model_path = project_root() / settings.model.tflite_path
    classifier = TfliteClassifier(model_path, settings.model.num_threads)
    cameras = {
        Lane.A: Camera(pi.camera_a, pi.reconnect_s),
        Lane.B: Camera(pi.camera_b, pi.reconnect_s),
    }
    link = SerialLink(pi.serial_port, pi.serial_baud, pi.reconnect_s)
    for camera in cameras.values():
        camera.start()
    run(PiLoop(settings, cameras, classifier, link), 1 / pi.fps)


if __name__ == "__main__":
    main()
