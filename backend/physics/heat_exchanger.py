"""Counterflow ε-NTU heat exchangers (CDU plate HX, district-heating recovery HX)."""

import numpy as np
from numpy.typing import ArrayLike

from physics.params import CduHxParams
from physics.properties import PG30, WATER, FloatOrArray

BALANCED_TOLERANCE = 1e-6
MIN_CAPACITY_RATE_W_PER_K = 1e-6


def effectiveness_counterflow(ntu: ArrayLike, capacity_ratio: ArrayLike) -> FloatOrArray:
    ntu_arr = np.maximum(np.asarray(ntu, dtype=float), 0.0)
    cr = np.minimum(np.maximum(np.asarray(capacity_ratio, dtype=float), 0.0), 1.0)
    balanced = np.abs(1.0 - cr) < BALANCED_TOLERANCE
    # evaluate the general branch with a dummy Cr where it would be 0/0, then pick per element
    cr_general = np.where(balanced, 0.5, cr)
    decay = np.exp(-ntu_arr * (1.0 - cr_general))
    general = (1.0 - decay) / (1.0 - cr_general * decay)
    return np.where(balanced, ntu_arr / (1.0 + ntu_arr), general)


def counterflow_duty(
    ua_w_per_k: ArrayLike,
    hot_capacity_rate: ArrayLike,
    cold_capacity_rate: ArrayLike,
    t_hot_in_c: ArrayLike,
    t_cold_in_c: ArrayLike,
) -> tuple[FloatOrArray, FloatOrArray]:
    """Heat duty [W] (positive hot -> cold) and effectiveness."""
    c_hot = np.maximum(np.asarray(hot_capacity_rate, dtype=float), MIN_CAPACITY_RATE_W_PER_K)
    c_cold = np.maximum(np.asarray(cold_capacity_rate, dtype=float), MIN_CAPACITY_RATE_W_PER_K)
    c_min = np.minimum(c_hot, c_cold)
    c_max = np.maximum(c_hot, c_cold)
    effectiveness = effectiveness_counterflow(np.asarray(ua_w_per_k) / c_min, c_min / c_max)
    duty = effectiveness * c_min * (np.asarray(t_hot_in_c) - np.asarray(t_cold_in_c))
    return duty, effectiveness


def _convective_property_factor(conductivity, specific_heat, viscosity) -> FloatOrArray:
    # R_conv ~ 1/h and Nu ~ Re^0.7 Pr^0.4  =>  h ~ m^0.7 k^0.6 cp^0.4 mu^-0.3
    return conductivity**-0.6 * specific_heat**-0.4 * viscosity**0.3


def cdu_hx_ua(
    hot_flow_kg_s: ArrayLike,
    cold_flow_kg_s: ArrayLike,
    t_hot_c: ArrayLike,
    t_cold_c: ArrayLike,
    hx: CduHxParams,
    fouling_fraction: ArrayLike = 0.0,
) -> FloatOrArray:
    """Overall conductance of the CDU plate HX (glycol hot side, water cold side), W/K."""
    r_total_ref = 1.0 / hx.ua_ref_w_per_k
    r_wall = (1.0 - hx.hot_side_share - hx.cold_side_share) * r_total_ref

    hot_ref_factor = _convective_property_factor(
        PG30.conductivity(hx.t_hot_ref_c), PG30.specific_heat(hx.t_hot_ref_c), PG30.viscosity(hx.t_hot_ref_c)
    )
    hot_factor = _convective_property_factor(
        PG30.conductivity(t_hot_c), PG30.specific_heat(t_hot_c), PG30.viscosity(t_hot_c)
    )
    cold_ref_factor = _convective_property_factor(
        WATER.conductivity(hx.t_cold_ref_c), WATER.specific_heat_j_per_kg_k, WATER.viscosity(hx.t_cold_ref_c)
    )
    cold_factor = _convective_property_factor(
        WATER.conductivity(t_cold_c), WATER.specific_heat_j_per_kg_k, WATER.viscosity(t_cold_c)
    )

    hot_flow = np.maximum(np.asarray(hot_flow_kg_s, dtype=float), 1e-6)
    cold_flow = np.maximum(np.asarray(cold_flow_kg_s, dtype=float), 1e-6)
    r_hot = (
        hx.hot_side_share * r_total_ref
        * (hot_flow / hx.hot_flow_ref_kg_s) ** -hx.flow_exponent
        * hot_factor / hot_ref_factor
    )
    r_cold = (
        hx.cold_side_share * r_total_ref
        * (cold_flow / hx.cold_flow_ref_kg_s) ** -hx.flow_exponent
        * cold_factor / cold_ref_factor
    )
    return 1.0 / ((1.0 + np.asarray(fouling_fraction)) * (r_hot + r_cold + r_wall))


def log_mean_temperature_difference(
    t_hot_in_c: float, t_hot_out_c: float, t_cold_in_c: float, t_cold_out_c: float
) -> float:
    """Counterflow LMTD; returns NaN when the terminal differences are not both positive."""
    dt_a = t_hot_in_c - t_cold_out_c
    dt_b = t_hot_out_c - t_cold_in_c
    if dt_a <= 0.0 or dt_b <= 0.0:
        return float("nan")
    if abs(dt_a - dt_b) < 1e-9:
        return dt_a
    return (dt_a - dt_b) / float(np.log(dt_a / dt_b))
