import time
from collections.abc import Iterator
from contextlib import contextmanager

import cv2
import numpy as np
from PIL import Image

from ambugreen.camera import Camera


def frame(value: int) -> np.ndarray:
    return np.full((4, 4, 3), value, dtype=np.uint8)


class FakeCapture:
    """Plays a list of frames and errors, then fails like an unplugged camera."""

    def __init__(self, *results: np.ndarray | Exception, opened: bool = True) -> None:
        self.results = list(results)
        self.opened = opened
        self.released = False

    def isOpened(self) -> bool:
        return self.opened

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self.results:
            return False, None
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return True, result

    def release(self) -> None:
        self.released = True


class FakeOpener:
    """Hands out captures in order, then closed ones."""

    def __init__(self, *captures: FakeCapture) -> None:
        self.captures = list(captures)

    def __call__(self, source: int | str) -> FakeCapture:
        return self.captures.pop(0) if self.captures else FakeCapture(opened=False)


@contextmanager
def running(*captures: FakeCapture) -> Iterator[Camera]:
    camera = Camera(0, reconnect_s=0.01, opener=FakeOpener(*captures))
    camera.start()
    try:
        yield camera
    finally:
        camera.stop()


def wait_for_red(camera: Camera, red: int) -> Image.Image:
    """The picture whose pixels have this red value, once it arrives."""
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        picture = camera.latest(time.monotonic(), max_age_s=10)
        if picture is not None and picture.getpixel((0, 0))[0] == red:
            return picture
        time.sleep(0.005)
    raise AssertionError(f"no picture with red {red} arrived")


def test_no_picture_before_the_first_frame() -> None:
    with running() as camera:
        assert camera.latest(time.monotonic(), max_age_s=10) is None


def test_picture_is_rgb() -> None:
    blue_in_bgr = frame(0)
    blue_in_bgr[:, :, 0] = 255
    with running(FakeCapture(blue_in_bgr)) as camera:
        assert wait_for_red(camera, 0).getpixel((0, 0)) == (0, 0, 255)


def test_the_same_picture_is_the_same_object() -> None:
    with running(FakeCapture(frame(7))) as camera:
        assert wait_for_red(camera, 7) is wait_for_red(camera, 7)


def test_old_picture_counts_as_lost() -> None:
    with running(FakeCapture(frame(7))) as camera:
        wait_for_red(camera, 7)
        assert camera.latest(time.monotonic(), max_age_s=1) is not None
        assert camera.latest(time.monotonic() + 1.1, max_age_s=1) is None


def test_reconnects_after_a_failed_read() -> None:
    first = FakeCapture(frame(1))
    with running(first, FakeCapture(frame(2))) as camera:
        wait_for_red(camera, 2)
        assert first.released


def test_missing_camera_keeps_trying() -> None:
    missing = [FakeCapture(opened=False), FakeCapture(opened=False)]
    with running(*missing, FakeCapture(frame(3))) as camera:
        wait_for_red(camera, 3)


def test_opencv_error_does_not_kill_the_reader() -> None:
    broken = FakeCapture(cv2.error("bad frame"))
    with running(broken, FakeCapture(frame(4))) as camera:
        wait_for_red(camera, 4)
        assert broken.released
