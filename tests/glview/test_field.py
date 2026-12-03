"""The scalar-to-colour mapping a fringe is drawn through.

Numpy in, uint8 out, so the band a value lands in is asserted rather than read
off a screenshot.
"""

from __future__ import annotations

import numpy as np
import pytest
from HBMToolbox.GlView import field


def test_the_ramp_runs_blue_to_red():
    ramp = field.table()
    assert ramp.shape == (field.BANDS, 3)
    assert ramp.dtype == np.uint8
    assert ramp[0][2] > ramp[0][0], "the low end is blue"
    assert ramp[-1][0] > ramp[-1][2], "the high end is red"


@pytest.mark.parametrize("bands", [1, 2, 16, 256])
def test_every_band_count_gives_that_many_bands(bands):
    assert field.table(bands).shape == (bands, 3)


def test_a_band_count_of_nothing_is_refused():
    with pytest.raises(ValueError):
        field.table(0)


def test_the_ends_of_the_range_land_in_the_end_bands():
    ramp = field.table()
    out = field.colours([0.0, 1.0], 0.0, 1.0)
    assert list(out[0]) == list(ramp[0])
    assert list(out[1]) == list(ramp[-1])


def test_a_value_outside_the_range_is_clamped_to_the_end_it_went_past():
    ramp = field.table()
    out = field.colours([-5.0, 99.0], 0.0, 1.0)
    assert list(out[0]) == list(ramp[0])
    assert list(out[1]) == list(ramp[-1])


def test_a_missing_value_keeps_its_base_rather_than_the_bottom_band():
    # The distinction the whole module turns on: a cell outside the selection,
    # or one that eroded, has no value -- and drawing it in the lowest band
    # says it has a low one, which is a different and wrong statement.
    base = np.array([[10, 20, 30], [40, 50, 60]], np.uint8)
    out = field.colours([np.nan, 0.5], 0.0, 1.0, base=base)
    assert list(out[0]) == [10, 20, 30]
    assert list(out[1]) != [40, 50, 60], "a value that is there is on the ramp"


def test_with_no_base_a_missing_value_is_a_grey_that_is_not_on_the_ramp():
    out = field.colours([np.nan], 0.0, 1.0)
    assert list(out[0]) == list(field.NO_VALUE)
    ramp = field.table()
    assert not any(list(out[0]) == list(band) for band in ramp)


def test_a_range_of_no_width_does_not_divide_by_zero():
    out = field.colours([3.0, 3.0], 3.0, 3.0)
    assert out.shape == (2, 3)


def test_the_range_ignores_values_that_are_not_there():
    assert field.range_of([np.nan, 1.0, np.inf, 5.0]) == (1.0, 5.0)


def test_an_empty_set_answers_a_unit_range_rather_than_infinities():
    assert field.range_of([]) == (0.0, 1.0)
    assert field.range_of([np.nan, np.nan]) == (0.0, 1.0)


def test_one_value_answers_a_range_with_width():
    low, high = field.range_of([7.0])
    assert high > low


def test_a_percentile_caps_the_high_end_against_an_outlier():
    # One eroded element at a thousand times the rest would otherwise flatten
    # the whole model into the bottom band.
    values = np.concatenate([np.linspace(0.0, 1.0, 99), [1000.0]])
    assert field.range_of(values)[1] == pytest.approx(1000.0)
    assert field.range_of(values, percentile=95)[1] < 2.0
