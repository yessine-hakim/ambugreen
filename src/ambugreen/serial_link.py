"""Serial link from the Pi to the Uno."""

import logging
from collections.abc import Callable

import serial

WRITE_TIMEOUT_S = 0.2  # a stuck link must not hold up the main loop

log = logging.getLogger(__name__)


class SerialLink:
    """Sends lines to the Uno. Reopens the port by itself after an error."""

    def __init__(
        self,
        port: str,
        baud: int,
        reconnect_s: float,
        opener: Callable[..., serial.Serial] = serial.Serial,
    ) -> None:
        self.port = port
        self.baud = baud
        self.reconnect_s = reconnect_s
        self.opener = opener
        self.connection: serial.Serial | None = None
        self.retry_at_s = float("-inf")
        self.lost = False

    def send(self, now_s: float, line: str) -> bool:
        """Whether the line was written."""
        if self.connection is None and now_s < self.retry_at_s:
            return False
        try:
            if self.connection is None:
                self.connection = self.opener(self.port, self.baud, write_timeout=WRITE_TIMEOUT_S)
                log.info("arduino on %s: connected", self.port)
            self.connection.write(line.encode())
        except OSError as error:  # every pyserial error is one
            self._give_up(now_s, error)
            return False
        self.lost = False
        return True

    def _give_up(self, now_s: float, error: OSError) -> None:
        if not self.lost:
            log.warning("arduino on %s: lost, trying to reconnect (%s)", self.port, error)
        self.lost = True
        self.retry_at_s = now_s + self.reconnect_s
        if self.connection is not None:
            self.connection.close()
            self.connection = None
