class ProtocolError(ValueError):
    """A serial line from the Pi does not follow the heartbeat format."""


class DatasetError(ValueError):
    """The labelled dataset is inconsistent with the export on disk."""
