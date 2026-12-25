"""Turn recorded ROS payloads into a typed `message` column.

An MCAP file carries the text definition of every message type it recorded, so a payload can
be decoded without a ROS installation or generated message classes. The engine compiles the
definition once per file and walks each payload into Arrow.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa

from batcher._internal.errors import SchemaError
from batcher._internal.native import engine

__all__ = ["MessageDecoder", "message_decoder"]

#: The (schema encoding, message encoding) pairs the engine decodes, and whether each is ROS 1.
_ROS = {("ros2msg", "cdr"): False, ("ros1msg", "ros1"): True}


class MessageDecoder:
    """Replaces a batch's encoded `data` column with the decoded `message` column."""

    __slots__ = ("_decoder", "type")

    def __init__(self, decoder: Any) -> None:
        self._decoder = decoder
        self.type = pa.struct(list(decoder.schema()))

    def decode(self, payloads: pa.Array) -> pa.Array:
        """Decode a `large_binary` array into one struct per payload."""
        fields = self._decoder.decode(pa.RecordBatch.from_arrays([payloads], names=["data"]))
        # A type with no fields still has one (empty) message per payload.
        if not fields.num_columns:
            return pa.array([{}] * len(payloads), self.type)
        return fields.to_struct_array()


def message_decoder(summary: Any, topics: list[str] | None, path: str) -> MessageDecoder:
    """Compile the decoder for the one message type `topics` carry in a file.

    Args:
        summary: The file's summary.
        topics: The topics being read, or None for all of them.
        path: The file, named in errors.

    Returns:
        The decoder.

    Raises:
        SchemaError: If the topics are absent, carry several message types, or are not ROS.
    """
    channels = [
        c
        for c in (summary.channels.values() if summary is not None else ())
        if topics is None or c.topic in topics
    ]
    if not channels:
        raise SchemaError(f"{path} records none of the topics to decode: {topics}")
    kinds = {}
    for channel in channels:
        schema = summary.schemas.get(channel.schema_id)
        if schema is None:
            raise SchemaError(f"topic {channel.topic!r} in {path} has no message definition")
        key = (schema.name, schema.encoding, channel.message_encoding, schema.data)
        kinds.setdefault(key, channel.topic)
    if len(kinds) > 1:
        found = sorted(f"{topic} ({name})" for (name, *_), topic in kinds.items())
        raise SchemaError(
            f"decode=True reads one message type at a time, and {path} has {len(kinds)}: "
            f"{', '.join(found)}. Pass topics=[...] naming topics of one type."
        )
    ((name, schema_encoding, message_encoding, text),) = kinds
    ros1 = _ROS.get((schema_encoding, message_encoding))
    if ros1 is None:
        raise SchemaError(
            f"cannot decode {name} in {path}: it is {message_encoding!r} described by "
            f"{schema_encoding!r}, and decode=True reads ROS 1 and ROS 2 messages. "
            "Read it without decode=True and decode the data column yourself."
        )
    try:
        return MessageDecoder(engine().RosDecoder(name, text.decode("utf-8"), ros1=ros1))
    except ValueError as exc:
        raise SchemaError(f"cannot decode {name} in {path}: {exc}") from exc
