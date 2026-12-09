from typing import Any

import serial

from ambugreen.serial_link import SerialLink

LINE = "HB v=t p=A\n"


class FakePort:
    def __init__(self, broken: bool = False) -> None:
        self.broken = broken
        self.written: list[bytes] = []
        self.closed = False

    def write(self, data: bytes) -> int:
        if self.broken:
            raise serial.SerialTimeoutException("Write timeout")
        self.written.append(data)
        return len(data)

    def close(self) -> None:
        self.closed = True


class FakeOpener:
    """Hands out ports in order; None stands for a missing port."""

    def __init__(self, *ports: FakePort | None) -> None:
        self.ports = list(ports)
        self.calls: list[tuple[tuple, dict[str, Any]]] = []

    def __call__(self, *args: Any, **kwargs: Any) -> FakePort:
        self.calls.append((args, kwargs))
        port = self.ports.pop(0)
        if port is None:
            raise serial.SerialException("no such port")
        return port


def make_link(opener: FakeOpener) -> SerialLink:
    return SerialLink("/dev/ttyACM0", 115200, reconnect_s=1, opener=opener)


def test_sends_the_line() -> None:
    port = FakePort()
    link = make_link(FakeOpener(port))
    assert link.send(0.0, LINE) is True
    assert port.written == [b"HB v=t p=A\n"]


def test_missing_port_does_not_crash() -> None:
    assert make_link(FakeOpener(None)).send(0.0, LINE) is False


def test_waits_before_reopening() -> None:
    opener = FakeOpener(None, FakePort())
    link = make_link(opener)
    link.send(0.0, LINE)
    assert link.send(0.5, LINE) is False
    assert len(opener.calls) == 1
    assert link.send(1.0, LINE) is True


def test_reopens_after_a_write_error() -> None:
    broken, healthy = FakePort(broken=True), FakePort()
    link = make_link(FakeOpener(broken, healthy))
    assert link.send(0.0, LINE) is False
    assert broken.closed
    assert link.send(1.0, LINE) is True
    assert healthy.written == [b"HB v=t p=A\n"]


def test_write_has_a_timeout() -> None:
    opener = FakeOpener(FakePort())
    make_link(opener).send(0.0, LINE)
    assert opener.calls == [(("/dev/ttyACM0", 115200), {"write_timeout": 0.2})]
