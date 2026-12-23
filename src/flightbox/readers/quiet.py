"""Both parser libraries report damage by printing. flightbox checks for damage itself."""

from __future__ import annotations

import contextlib
import io
from collections.abc import Generator


class _Discard(io.TextIOBase):
    """Keeps nothing: a hostile log can make a parser print far more than the log holds."""

    def write(self, text: str, /) -> int:
        return len(text)


@contextlib.contextmanager
def silenced() -> Generator[None]:
    sink = _Discard()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        yield
