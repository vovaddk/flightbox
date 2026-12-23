"""Checks on a ULog file before the real parser sees it.

pyulog expands nested array types into Python lists. The size of one array is limited, but
nesting multiplies, so a file of a few hundred bytes could ask for billions of fields. The
guard computes the expanded size with plain arithmetic first.

It also walks the message headers, because pyulog accepts a log that ends in the middle of
a message without saying so.

Format: https://docs.px4.io/main/en/dev_log/ulog_file_format
"""

from __future__ import annotations

import struct
from typing import BinaryIO

from flightbox.errors import LogError

MAGIC = b"\x55\x4c\x6f\x67\x01\x12\x35"
HEADER_SIZE = 16
MAX_FIELDS = 20_000
"""Largest real PX4 topics have a few hundred fields after flattening."""

MAX_TOTAL_FIELDS = 1_000_000
"""Over all subscriptions, because the parser expands each one separately."""

BASIC_TYPES = frozenset(
    (
        *("int8_t", "uint8_t", "int16_t", "uint16_t", "int32_t", "uint32_t"),
        *("int64_t", "uint64_t", "float", "double", "bool", "char"),
    )
)
KNOWN_TYPES = frozenset(b"FDIMPQARSOLCB")
SYNC = b"\x2f\x73\x13\x20\x25\x0c\xbb\x12"

type Fields = list[tuple[str, int]]


def check_ulog(stream: BinaryIO, name: str) -> str | None:
    """Return a description of structural damage, or None. Raise if the file is hostile."""
    header = stream.read(HEADER_SIZE)
    if len(header) < HEADER_SIZE or not header.startswith(MAGIC):
        raise LogError(f"{name}: not a ULog file")
    position = HEADER_SIZE
    formats: dict[str, Fields] = {}
    subscriptions: list[str] = []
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
        if kind == ord("F"):
            _add_format(formats, body)
        elif kind == ord("A"):
            subscriptions.append(body[3:].decode("utf-8", "ignore"))
        position += 3 + size

    total = 0
    for topic in subscriptions:
        fields = _expanded_size(topic, formats, 0)
        total += fields
        if fields > MAX_FIELDS or total > MAX_TOTAL_FIELDS:
            raise LogError(f"{name}: refused, message format {topic[:40]!r} expands too far")
    return problem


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


def _add_format(formats: dict[str, Fields], body: bytes) -> None:
    name, _, definition = body.decode("utf-8", "ignore").partition(":")
    fields: Fields = []
    for item in definition.split(";"):
        type_name, _, rest = item.split(" ")[0].partition("[")
        if not type_name:
            continue
        digits = rest.partition("]")[0]
        count = int(digits) if digits.isascii() and digits.isdigit() and len(digits) < 9 else 1
        fields.append((type_name, max(count, 1)))
    formats[name] = fields


def _expanded_size(name: str, formats: dict[str, Fields], depth: int) -> int:
    """Number of fields after flattening, or something above MAX_FIELDS.

    Every entry counts as at least one, so the total also limits the work done here.
    """
    if depth > 8:
        return MAX_FIELDS + 1  # too deep, or a type that contains itself
    total = 0
    for type_name, count in formats.get(name, []):
        size = 1 if type_name in BASIC_TYPES else _expanded_size(type_name, formats, depth + 1)
        total += count * size
        if total > MAX_FIELDS:
            break
    return max(total, 1)
