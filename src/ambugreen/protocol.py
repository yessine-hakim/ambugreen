"""Serial line format between the Pi and the Uno: "HB v=<model_version> p=<A|B|->\n"."""

import re

from ambugreen.exceptions import ProtocolError
from ambugreen.schema import Lane, PiMessage

NO_PRIORITY = "-"
_LINE = re.compile(r"HB v=(\S+) p=([AB-])\r?\n?")


def encode_message(msg: PiMessage) -> str:
    return f"HB v={msg.model_version} p={msg.priority or NO_PRIORITY}\n"


def decode_message(line: str) -> PiMessage:
    match = _LINE.fullmatch(line)
    if match is None:
        raise ProtocolError(f"not a heartbeat line: {line!r}")
    version, priority = match.groups()
    return PiMessage(version, None if priority == NO_PRIORITY else Lane(priority))
