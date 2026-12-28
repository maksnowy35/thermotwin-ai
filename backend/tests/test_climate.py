"""Warsaw typical year: it must reproduce the normals it was built from and stay physical."""

import numpy as np
import pytest

from sim.climate import (
    DAYS_IN_MONTH,
    HOURS_PER_YEAR,
    MONTHLY_MEAN_C,
    MONTHLY_MEAN_MAX_C,
    MONTHLY_MEAN_MIN_C,
    MONTHLY_MEAN_RH_PCT,
    warsaw_typical_year,
)


@pytest.fixture(scope="module")
def year():
    return warsaw_typical_year()


def monthly(values: np.ndarray, month: np.ndarray) -> np.ndarray:
    return np.array([values[month == m].mean() for m in range(1, 13)])


def test_one_value_per_hour_of_a_365_day_year(year):
    assert len(year.t_dry_bulb_c) == HOURS_PER_YEAR == 24 * DAYS_IN_MONTH.sum()
    assert np.bincount(year.month)[1:].tolist() == (24 * DAYS_IN_MONTH).tolist()


def test_monthly_means_reproduce_the_normals(year):
    assert np.allclose(monthly(year.t_dry_bulb_c, year.month), MONTHLY_MEAN_C, atol=1e-6)


def test_daily_range_follows_the_normal_max_and_min(year):
    by_day = year.t_dry_bulb_c.reshape(365, 24)
    daily_range = by_day.max(axis=1) - by_day.min(axis=1)
    month_of_day = np.repeat(np.arange(1, 13), DAYS_IN_MONTH)
    assert np.allclose(monthly(daily_range, month_of_day), MONTHLY_MEAN_MAX_C - MONTHLY_MEAN_MIN_C, atol=0.6)


def test_humidity_matches_the_normals_and_stays_physical(year):
    assert np.allclose(monthly(year.rh_pct, year.month), MONTHLY_MEAN_RH_PCT, atol=2.0)
    assert np.all((year.rh_pct > 20.0) & (year.rh_pct <= 100.0))
    assert np.all(year.t_wet_bulb_c <= year.t_dry_bulb_c + 1e-9)


def test_the_year_has_weather_not_just_a_climatology(year):
    # Warsaw sees frost below -10 °C and summer afternoons near 30 °C in a typical year
    assert -20.0 < year.t_dry_bulb_c.min() < -10.0
    assert 27.0 < year.t_dry_bulb_c.max() < 34.0
    # the warmest hour of the day on average is mid-afternoon
    assert int(np.argmax(year.t_dry_bulb_c.reshape(365, 24).mean(axis=0))) == 15


def test_seeded_and_reproducible():
    assert np.array_equal(warsaw_typical_year(5).t_dry_bulb_c, warsaw_typical_year(5).t_dry_bulb_c)
    assert not np.array_equal(warsaw_typical_year(5).t_dry_bulb_c, warsaw_typical_year(6).t_dry_bulb_c)
