"""One lane's camera: a USB webcam or a phone's video stream."""

import logging
from collections.abc import Callable
from threading import Event, Thread
from time import monotonic

import cv2
from PIL import Image

STREAM_TIMEOUT_MS = 5000

log = logging.getLogger(__name__)


def open_capture(source: int | str) -> cv2.VideoCapture:
    is_webcam_path = isinstance(source, str) and source.startswith("/dev/")
    if isinstance(source, str) and not is_webcam_path:
        timeouts = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, cv2.CAP_PROP_READ_TIMEOUT_MSEC]
        params = [value for prop in timeouts for value in (prop, STREAM_TIMEOUT_MS)]
        return cv2.VideoCapture(source, cv2.CAP_FFMPEG, params)
    if is_webcam_path:
        capture = cv2.VideoCapture(source, cv2.CAP_V4L2)
    else:
        capture = cv2.VideoCapture(source)
    # MJPG: two uncompressed streams can exceed what one USB bus carries.
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return capture


class Camera:
    """Reads in the background and keeps only the newest picture. Reconnects by itself."""

    def __init__(
        self,
        source: int | str,
        reconnect_s: float,
        opener: Callable[[int | str], cv2.VideoCapture] = open_capture,
    ) -> None:
        self.source = source
        self.reconnect_s = reconnect_s
        self.opener = opener
        # Picture and arrival time, replaced as one tuple so a reader never sees half of each.
        self.newest: tuple[Image.Image, float] | None = None
        self.working: bool | None = None  # None until the first attempt
        self.stopping = Event()
        self.thread = Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stopping.set()
        self.thread.join(timeout=1)

    def latest(self, now_s: float, max_age_s: float) -> Image.Image | None:
        """The newest picture, the same object until another arrives. None if it is too old."""
        newest = self.newest
        if newest is None or now_s - newest[1] > max_age_s:
            return None
        return newest[0]

    def _run(self) -> None:
        while not self.stopping.is_set():
            try:
                self._read_until_failure()
            except cv2.error as error:
                log.debug("camera %s: %s", self.source, error)
            self._set_working(False)
            self.stopping.wait(self.reconnect_s)

    def _read_until_failure(self) -> None:
        capture = self.opener(self.source)
        try:
            while capture.isOpened() and not self.stopping.is_set():
                ok, frame = capture.read()
                if not ok:
                    return
                picture = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                self.newest = (picture, monotonic())
                self._set_working(True)
        finally:
            capture.release()

    def _set_working(self, working: bool) -> None:
        if working is self.working:
            return
        self.working = working
        if working:
            log.info("camera %s: connected", self.source)
        else:
            log.warning("camera %s: lost, trying to reconnect", self.source)
