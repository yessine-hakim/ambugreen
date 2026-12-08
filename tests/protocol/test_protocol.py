import pytest

from ambugreen.exceptions import ProtocolError
from ambugreen.protocol import decode_message, encode_message
from ambugreen.schema import Lane, PiMessage


@pytest.mark.parametrize("priority", [Lane.A, Lane.B, None])
def test_round_trip(priority: Lane | None) -> None:
    msg = PiMessage(model_version="3f2a9c1d", priority=priority)
    line = encode_message(msg)
    assert line == f"HB v=3f2a9c1d p={priority or '-'}\n"
    assert decode_message(line) == msg


@pytest.mark.parametrize("line", ["HB v=1 p=C\n", "hello\n"])
def test_garbage_raises(line: str) -> None:
    with pytest.raises(ProtocolError):
        decode_message(line)
