"""Thermophysical properties of the two working fluids.

PG30 correlations were fitted to manufacturer tabulated data for a 30 vol% propylene-glycol
heat-transfer fluid (DOWCAL 200, 0-100 °C). c_p is linear in T, which gives an exact closed-form
enthalpy and its inverse; the loop model relies on that for conservative energy bookkeeping.
All functions accept floats or NumPy arrays (temperatures in °C).
"""

import numpy as np
from numpy.typing import ArrayLike

FloatOrArray = float | np.ndarray


class PropyleneGlycol30:
    name = "PG30 (30 vol% propylene glycol / water)"
    valid_range_c = (0.0, 100.0)

    _rho = (1041.0, -0.60)
    _cp = (3820.0, 2.68)
    _k = (0.417, 1.32e-3, -6.4e-6)
    _mu_vogel = (-3.896, 702.7, 118.08)  # ln(mu / mPa s) = A + B / (T + C)

    @staticmethod
    def density(t_c: ArrayLike) -> FloatOrArray:
        a, b = PropyleneGlycol30._rho
        return a + b * np.asarray(t_c, dtype=float)

    @staticmethod
    def specific_heat(t_c: ArrayLike) -> FloatOrArray:
        c0, c1 = PropyleneGlycol30._cp
        return c0 + c1 * np.asarray(t_c, dtype=float)

    @staticmethod
    def enthalpy(t_c: ArrayLike) -> FloatOrArray:
        """Specific enthalpy relative to 0 °C, J/kg."""
        c0, c1 = PropyleneGlycol30._cp
        t = np.asarray(t_c, dtype=float)
        return c0 * t + 0.5 * c1 * t * t

    @staticmethod
    def temperature_from_enthalpy(h_j_per_kg: ArrayLike) -> FloatOrArray:
        c0, c1 = PropyleneGlycol30._cp
        h = np.asarray(h_j_per_kg, dtype=float)
        return (-c0 + np.sqrt(c0 * c0 + 2.0 * c1 * h)) / c1

    @staticmethod
    def viscosity(t_c: ArrayLike) -> FloatOrArray:
        """Dynamic viscosity, Pa s."""
        a, b, c = PropyleneGlycol30._mu_vogel
        t = np.asarray(t_c, dtype=float)
        return 1e-3 * np.exp(a + b / (t + c))

    @staticmethod
    def conductivity(t_c: ArrayLike) -> FloatOrArray:
        k0, k1, k2 = PropyleneGlycol30._k
        t = np.asarray(t_c, dtype=float)
        return k0 + k1 * t + k2 * t * t

    @staticmethod
    def prandtl(t_c: ArrayLike) -> FloatOrArray:
        return (
            PropyleneGlycol30.specific_heat(t_c)
            * PropyleneGlycol30.viscosity(t_c)
            / PropyleneGlycol30.conductivity(t_c)
        )


class Water:
    name = "Water"
    specific_heat_j_per_kg_k = 4180.0

    @staticmethod
    def density(t_c: ArrayLike) -> FloatOrArray:
        """Tanaka et al. (2001), accurate to ~1e-4 relative between 0 and 40 °C, ~1e-3 to 80 °C."""
        t = np.asarray(t_c, dtype=float)
        return 999.97495 * (1.0 - (t - 3.983035) ** 2 * (t + 301.797) / (522528.9 * (t + 69.34881)))

    @staticmethod
    def specific_heat(t_c: ArrayLike) -> FloatOrArray:
        return np.full_like(np.asarray(t_c, dtype=float), Water.specific_heat_j_per_kg_k)

    @staticmethod
    def enthalpy(t_c: ArrayLike) -> FloatOrArray:
        return Water.specific_heat_j_per_kg_k * np.asarray(t_c, dtype=float)

    @staticmethod
    def viscosity(t_c: ArrayLike) -> FloatOrArray:
        """Vogel equation, Pa s."""
        t_k = np.asarray(t_c, dtype=float) + 273.15
        return 2.414e-5 * 10.0 ** (247.8 / (t_k - 140.0))

    @staticmethod
    def conductivity(t_c: ArrayLike) -> FloatOrArray:
        t = np.asarray(t_c, dtype=float)
        return 0.5706 + 1.756e-3 * t - 6.46e-6 * t * t


PG30 = PropyleneGlycol30()
WATER = Water()
AIR_SPECIFIC_HEAT_J_PER_KG_K = 1006.0
WATER_LATENT_HEAT_J_PER_KG = 2.43e6
