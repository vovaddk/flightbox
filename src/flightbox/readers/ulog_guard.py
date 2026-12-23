"""Two protections around pyulog, which was not written for untrusted files.

pyulog expands nested array types into Python lists. The size of one array is limited, but
nesting multiplies, so a file of a few hundred bytes could ask for billions of fields. The
limit sits inside the parser, at the place where the fields are made. Working out the size
beforehand would need a second parser that agrees with pyulog on every malformed file.

``check_ulog`` walks the message headers, because pyulog accepts a log that ends in the
middle of a message without saying so.

Format: https://docs.px4.io/main/en/dev_log/ulog_file_format
"""

from __future__ import annotations

import struct
from typing import Any, BinaryIO

from pyulog import ULog

from flightbox.errors import LogError

MAGIC = b"\x55\x4c\x6f\x67\x01\x12\x35"
HEADER_SIZE = 16
MAX_FIELDS = 20_000
"""Largest real PX4 topics have a few hundred fields after flattening."""

MAX_TOTAL_FIELDS = 1_000_000
"""Over all subscriptions, because the parser expands each one separately."""

MAX_NAME = 256
"""Characters in one field name and in the path to it. Every expanded field has a copy."""

MAX_DEPTH = 8

KNOWN_TYPES = frozenset(b"FDIMPQARSOLCB")
SYNC = b"\x2f\x73\x13\x20\x25\x0c\xbb\x12"


def check_ulog(stream: BinaryIO, name: str) -> str | None:
    """Return a description of structural damage, or None."""
    header = stream.read(HEADER_SIZE)
    if len(header) < HEADER_SIZE or not header.startswith(MAGIC):
        raise LogError(f"{name}: not a ULog file")
    position = HEADER_SIZE
    problem: str | None = None
    while head := stream.read(3):
        if len(head) < 3:
            problem = problem or f"the log is truncated: it ends at byte {position + len(head)}"
            break
        size, kind = struct.unpack("<HB", head)
        # Same rule as pyulog: an unknown type with a sane size is a newer format, not damage.
        if kind not in KNOWN_TYPES and (kind == 0 or size == 0 or size > 10_000):
            problem = problem or f"the log is corrupt: invalid message at byte {position}"
            position = _after_next_sync(stream, position + 1)
            continue
        body = stream.read(size)
        if len(body) < size:
            problem = problem or f"the log is truncated: the message at byte {position} is cut off"
            break
        position += 3 + size

    return problem


def parse_ulog(stream: BinaryIO, name: str, topics: list[str]) -> Any:
    """Run pyulog with a limit on the fields it may create. Raise LogError above it."""
    library: Any = ULog  # no type information
    total = 0

    class Subscription(library._MessageAddLogged):
        def _parse_nested_type(self, prefix_str: str, type_name: str, message_formats: Any) -> None:
            nonlocal total
            fields: list[tuple[str, int, str]] = message_formats[type_name].fields
            # The size of a nested type is counted when this method is called for it. Its entry
            # here and the call itself cost 1 each, so that all work done has a price.
            basic = library._UNPACK_TYPES
            own = 1 + sum(max(size, 1) if kind in basic else 1 for kind, size, _ in fields)
            total += own
            self.expanded = getattr(self, "expanded", 0) + own
            if (
                self.expanded > MAX_FIELDS
                or total > MAX_TOTAL_FIELDS
                or prefix_str.count(".") > MAX_DEPTH
                or max(len(prefix_str), *(len(field) for _, _, field in fields), 0) > MAX_NAME
            ):
                topic = str(self.message_name)[:40]
                raise LogError(f"{name}: refused, message format {topic!r} expands too far")
            library._MessageAddLogged._parse_nested_type(
                self, prefix_str, type_name, message_formats
            )

    class BoundedULog(library):
        _MessageAddLogged = Subscription

    return BoundedULog(stream, message_name_filter_list=topics)


def _after_next_sync(stream: BinaryIO, position: int) -> int:
    """Move behind the next sync marker, or to the end of the file."""
    stream.seek(position)
    overlap = b""
    while chunk := stream.read(1 << 16):
        data = overlap + chunk
        found = data.find(SYNC)
        if found >= 0:
            target = position - len(overlap) + found + len(SYNC)
            stream.seek(target)
            return target
        position += len(chunk)
        overlap = data[-(len(SYNC) - 1) :]
    return position
