"""Open any supported log as a :class:`flightbox.model.FlightLog`."""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

from flightbox.errors import LogError
from flightbox.model import FlightLog
from flightbox.readers.ulog_guard import MAGIC

DATAFLASH_SYNC = b"\xa3\x95"
MAX_FILE_BYTES = 512 * 1024**2
"""The parsers keep the whole log in memory, several times the size of the file."""


def read_log(path: Path, *, allow_damaged: bool = False, cells: int | None = None) -> FlightLog:
    """Read a log. The format is detected from the content, not from the file name.

    A truncated or corrupt file raises :class:`DamagedLogError`. With ``allow_damaged`` the
    readable part is returned and marked, because a log that was cut off by a crash or a
    power loss is often the most interesting one. ``cells`` overrides the cell count of every
    battery, for logs that do not contain it.
    """
    log = _read(path, allow_damaged)
    if cells is None:
        return log
    batteries = tuple(
        dataclasses.replace(b, cells=cells, cells_source="given by you") for b in log.batteries
    )
    notes = tuple(n for n in log.notes if "--cells" not in n)
    return dataclasses.replace(log, batteries=batteries, notes=notes)


def _read(path: Path, allow_damaged: bool) -> FlightLog:
    try:
        size = path.stat().st_size
        if not path.is_file():
            raise LogError(f"{path.name}: not a file")
        if size > MAX_FILE_BYTES:
            raise LogError(f"{path.name}: larger than {MAX_FILE_BYTES // 1024**2} MiB, refused")
        with path.open("rb") as stream:
            head = stream.read(len(MAGIC))
            stream.seek(0)
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError as error:
        raise LogError(f"{path.name}: {error.strerror or 'cannot be opened'}") from error

    if head.startswith(MAGIC):
        from flightbox.readers.px4 import read_px4  # noqa: PLC0415 - load one parser, not both

        return read_px4(path, digest, allow_damaged)
    if head.startswith(DATAFLASH_SYNC):
        from flightbox.readers.ardupilot import read_ardupilot  # noqa: PLC0415

        return read_ardupilot(path, digest, allow_damaged)
    if not head:
        raise LogError(f"{path.name}: the file is empty")
    raise LogError(f"{path.name}: neither an ArduPilot DataFlash .bin nor a PX4 ULog file")
