from __future__ import annotations

import numpy as np

from flightbox.readers.table import Clock


def test_one_corrupt_timestamp_does_not_stretch_the_log() -> None:
    clock = Clock.from_timestamps([np.array([5e6, 6e6, 1e18]), np.array([7e6])])
    assert clock is not None
    assert clock.duration == 2


def test_two_timestamps_far_apart() -> None:
    """Found by fuzzing: the average of both is near neither of them."""
    clock = Clock.from_timestamps([np.array([5e6, 1e18])])
    assert clock is not None
    assert clock.duration == 0


def test_no_usable_timestamps() -> None:
    assert Clock.from_timestamps([]) is None
    assert Clock.from_timestamps([np.array([np.nan])]) is None
