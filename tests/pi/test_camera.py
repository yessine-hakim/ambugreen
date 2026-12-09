import time
from collections.abc import Iterator
from contextlib import contextmanager

import cv2
import numpy as np
import pytest
from PIL import Image

from ambugreen.camera import Camera, open_capture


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


class FakeVideoCapture:
    """Records how OpenCV was asked to open a camera."""

    def __init__(self, *args: object) -> None:
        self.args = args
        self.properties: dict[int, float] = {}

    def set(self, prop: int, value: float) -> None:
        self.properties[prop] = value


WEBCAM_PATH = "/dev/v4l/by-path/usb-0:1.2:1.0-video-index0"
PHONE = "http://192.168.1.20:8080/video"


@pytest.mark.parametrize(
    ("source", "args"), [(2, (2,)), (WEBCAM_PATH, (WEBCAM_PATH, cv2.CAP_V4L2))]
)
def test_webcams_open_compressed(
    source: int | str, args: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cv2, "VideoCapture", FakeVideoCapture)
    capture = open_capture(source)
    assert capture.args == args
    assert capture.properties[cv2.CAP_PROP_FOURCC] == cv2.VideoWriter_fourcc(*"MJPG")
    assert capture.properties[cv2.CAP_PROP_FRAME_WIDTH] == 640
    assert capture.properties[cv2.CAP_PROP_FRAME_HEIGHT] == 480


def test_phones_open_as_streams(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cv2, "VideoCapture", FakeVideoCapture)
    assert open_capture(PHONE).args[:2] == (PHONE, cv2.CAP_FFMPEG)
