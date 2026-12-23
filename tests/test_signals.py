from __future__ import annotations

import numpy as np
import pytest

from flightbox.model import Interval, Track
from flightbox.rules.signals import (
    interpolate,
    interpolate_angle,
    moving_mean,
    sustained,
    within,
    wrap,
)

T = np.arange(0, 20, 0.5)


def test_sustained_bridges_one_dropout_but_not_a_hole_in_the_log() -> None:
    condition = (T >= 5) & (T <= 10) & (T != 7)
    assert sustained(T, condition, 3) == (Interval(5.0, 10.5),)
    holed = np.concatenate((T[T < 7], T[T > 9]))
    condition = (holed >= 5) & (holed <= 10)
    assert sustained(holed, condition, 1) == (Interval(5.0, 7.0), Interval(9.5, 10.5))


def test_sustained_ignores_short_periods() -> None:
    assert sustained(T, (T >= 5) & (T <= 6), 3) == ()


def test_within_trims_both_ends() -> None:
    kept = T[within(T, [Interval(2, 10)], trim=2)]
    assert (kept.min(), kept.max()) == (4, 8)


def test_wrap_and_angle_interpolation_cross_the_seam() -> None:
    assert np.degrees(wrap(np.radians([190.0, -190.0]))) == pytest.approx([-170, 170])
    middle = interpolate_angle(np.array([0.5]), np.array([0.0, 1.0]), np.radians([350.0, 10.0]))
    assert np.degrees(middle)[0] == pytest.approx(0, abs=1e-9)


def test_interpolate_skips_nan_and_does_not_extrapolate() -> None:
    out = interpolate(
        np.array([-1.0, 1.0, 3.0]), np.array([0.0, 1.0, 2.0]), np.array([0, np.nan, 4])
    )
    assert np.isnan(out[[0, 2]]).all()
    assert out[1] == 2


def test_moving_mean_removes_a_slope() -> None:
    middle = (T > 5) & (T < 15)
    assert moving_mean(T, 3 * T, 4.0)[middle] == pytest.approx(3 * T[middle])


@pytest.mark.parametrize("times", [[], [0.0, 0.0], [1.0, 0.0], [0.0, np.nan]])
def test_track_rejects_bad_time_axes(times: list[float]) -> None:
    with pytest.raises(ValueError, match="track"):
        Track(np.array(times))
