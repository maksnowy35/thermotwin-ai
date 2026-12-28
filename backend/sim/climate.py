"""Typical-year weather for Warsaw, synthesised from 1991-2020 monthly normals.

This is not a measured test reference year. It is an hourly year built from monthly statistics,
which is what the annual evaluation needs (how many hours the plant spends at each ambient
condition) while every input stays traceable to a published normal:

* monthly mean temperature: WMO station 12375 Warszawa-Okecie, 1991-2020 normals as published by
  the Japan Meteorological Agency (https://www.data.jma.go.jp/cpd/monitor/nrmlist/NrmMonth.php?stn=12375);
* mean daily maximum and minimum, for the diurnal range: weatherandclimate.eu, station 12375
  (https://www.weatherandclimate.eu/climate/12375), consistent with the JMA means;
* monthly mean relative humidity, 1991-2020: climatestotravel.com/climate/poland/warsaw.

Construction:
1. daily mean temperature: periodic cubic interpolation of the monthly means, iterated so that each
   month's average reproduces its normal exactly;
2. weather: a seeded AR(1) day-to-day anomaly (persistence 0.75, standard deviation 5.5 K in January
   to 2.0 K in July), with its monthly means removed so the normals still hold;
3. diurnal cycle: a cosine with the month's mean daily range, coolest at 03:00 and warmest at 15:00;
4. humidity: the vapour pressure is held constant over each day and chosen so that the day's mean
   relative humidity matches the interpolated monthly normal; hourly RH follows from temperature.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline

from physics.psychrometrics import wet_bulb_stull

DAYS_IN_MONTH = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
HOURS_PER_YEAR = 8760
MONTHLY_MEAN_C = np.array([-1.5, -0.4, 3.2, 9.2, 14.3, 17.7, 19.7, 19.1, 14.0, 8.6, 3.9, -0.1])
MONTHLY_MEAN_MAX_C = np.array([1.0, 2.7, 7.4, 14.5, 19.8, 23.1, 25.2, 24.7, 19.0, 12.9, 6.5, 2.3])
MONTHLY_MEAN_MIN_C = np.array([-4.0, -3.3, -0.6, 4.0, 8.8, 12.4, 14.5, 13.9, 9.5, 5.0, 1.3, -2.5])
MONTHLY_MEAN_RH_PCT = np.array([87.0, 83.0, 75.0, 66.0, 66.0, 68.0, 69.0, 70.0, 78.0, 83.0, 89.0, 89.0])
PERSISTENCE = 0.75
WARMEST_HOUR = 15.0


@dataclass(frozen=True)
class TypicalYear:
    month: np.ndarray  # 1..12 for every hour
    day_of_year: np.ndarray  # 0..364
    hour_of_day: np.ndarray
    t_dry_bulb_c: np.ndarray
    rh_pct: np.ndarray
    t_wet_bulb_c: np.ndarray


def _month_of_day() -> np.ndarray:
    return np.repeat(np.arange(12), DAYS_IN_MONTH)


def _monthly_means(daily: np.ndarray) -> np.ndarray:
    return np.array([chunk.mean() for chunk in np.split(daily, np.cumsum(DAYS_IN_MONTH)[:-1])])


def _periodic_daily(monthly: np.ndarray) -> np.ndarray:
    """Smooth daily curve through mid-month values, periodic over the year."""
    mid_month = np.cumsum(DAYS_IN_MONTH) - DAYS_IN_MONTH / 2.0
    knots = np.concatenate([mid_month, [mid_month[0] + 365.0]])
    spline = CubicSpline(knots, np.concatenate([monthly, [monthly[0]]]), bc_type="periodic")
    return spline((np.arange(365) + 0.5 - mid_month[0]) % 365.0 + mid_month[0])


def _mean_preserving_daily(monthly: np.ndarray) -> np.ndarray:
    control = monthly.copy()
    for _ in range(20):
        daily = _periodic_daily(control)
        control += monthly - _monthly_means(daily)
    return _periodic_daily(control)


def _saturation_pressure_hpa(t_c: np.ndarray) -> np.ndarray:
    # Magnus form (Alduchov & Eskridge 1996), over water
    return 6.1094 * np.exp(17.625 * t_c / (t_c + 243.04))


@lru_cache(maxsize=4)
def warsaw_typical_year(seed: int = 2026) -> TypicalYear:
    rng = np.random.default_rng(seed)
    days = np.arange(365)
    month_of_day = _month_of_day()

    daily_mean = _mean_preserving_daily(MONTHLY_MEAN_C)
    spread = 3.75 + 1.75 * np.cos(2.0 * np.pi * (days - 15.0) / 365.0)
    anomaly = np.zeros(365)
    for day in range(1, 365):
        anomaly[day] = PERSISTENCE * anomaly[day - 1] + spread[day] * np.sqrt(1.0 - PERSISTENCE**2) * rng.normal()
    anomaly -= _monthly_means(anomaly)[month_of_day]
    daily_mean = daily_mean + anomaly

    hours = np.arange(HOURS_PER_YEAR)
    day_of_year = hours // 24
    hour_of_day = hours % 24
    # day means sit at noon; interpolate between them so fronts arrive gradually, not at midnight
    day_centres = np.arange(-1, 366) * 24.0 + 12.0
    extended = np.concatenate([[daily_mean[-1]], daily_mean, [daily_mean[0]]])
    hourly_mean = np.interp(hours + 0.5, day_centres, extended)
    # the interpolation smooths each month's mean slightly; put it back exactly
    month_of_hour = month_of_day[day_of_year]
    smoothed_means = np.bincount(month_of_hour, hourly_mean) / np.bincount(month_of_hour)
    hourly_mean += (MONTHLY_MEAN_C - smoothed_means)[month_of_hour]

    daily_range = _periodic_daily(MONTHLY_MEAN_MAX_C - MONTHLY_MEAN_MIN_C)
    t_db = hourly_mean + 0.5 * daily_range[day_of_year] * np.cos(2.0 * np.pi * (hour_of_day - WARMEST_HOUR) / 24.0)

    daily_rh = _periodic_daily(MONTHLY_MEAN_RH_PCT) / 100.0
    inverse_saturation = (1.0 / _saturation_pressure_hpa(t_db)).reshape(365, 24)
    vapour_pressure = daily_rh / inverse_saturation.mean(axis=1)
    rh = np.minimum(np.repeat(vapour_pressure, 24) / _saturation_pressure_hpa(t_db), 1.0) * 100.0

    return TypicalYear(
        month=month_of_hour + 1,
        day_of_year=day_of_year,
        hour_of_day=hour_of_day,
        t_dry_bulb_c=t_db,
        rh_pct=rh,
        t_wet_bulb_c=np.asarray(wet_bulb_stull(t_db, np.minimum(rh, 99.0))),
    )
