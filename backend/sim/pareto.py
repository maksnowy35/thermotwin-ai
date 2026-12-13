"""Design-space sweep: flow x cold-plate resistance x supply temperature, all integrated at once.

Every design point gets its own two-node rack model (junction + return fluid) and all of them are
stacked into one state vector, so a single vectorised RK45 call simulates the whole grid through
the same training burst. Supply temperature is assumed perfectly regulated (CDU sized for it);
the facility plant power for that supply temperature is evaluated along the load profile.
"""

import logging
import time
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from physics.cold_plate import rack_conductance, rack_heat_capacity, throttle_fraction
from physics.hydraulics import (
    hydraulic_efficiency,
    motor_vfd_efficiency,
    solve_operating_point,
    speed_for_flow,
    tcs_pressure_drop,
)
from physics.params import DEFAULT_PARAMS, LPM_PER_M3_S, TwinParams
from physics.plant import facility_plant, facility_pump_power
from physics.properties import PG30, WATER
from physics.psychrometrics import wet_bulb_stull

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SweepSpec:
    flows_lpm: tuple[float, ...] = tuple(np.linspace(110.0, 330.0, 12).round(1))
    r_scales: tuple[float, ...] = (0.6, 0.75, 0.9, 1.0, 1.15, 1.3, 1.5)
    supply_temps_c: tuple[float, ...] = (30.0, 34.0, 38.0, 42.0)
    base_load_kw: float = 85.0
    burst_kw: float = 150.0
    burst_at_s: float = 60.0
    duration_s: float = 600.0
    ambient_c: float = 22.0
    rh_pct: float = 50.0
    plant_approach_k: float = 3.0


def _load_profile(spec: SweepSpec, times: np.ndarray) -> np.ndarray:
    rise = np.clip((times - spec.burst_at_s) / 10.0, 0.0, 1.0)
    return 1e3 * (spec.base_load_kw + (spec.burst_kw - spec.base_load_kw) * rise * rise * (3.0 - 2.0 * rise))


def pareto_front(cost: np.ndarray, peak: np.ndarray, feasible: np.ndarray) -> np.ndarray:
    """Indices of non-dominated feasible points (minimise both), ordered by cost."""
    candidates = np.flatnonzero(feasible)
    order = candidates[np.lexsort((peak[candidates], cost[candidates]))]
    front, best_peak = [], np.inf
    for index in order:
        if peak[index] < best_peak - 1e-9:
            front.append(int(index))
            best_peak = peak[index]
    return np.array(front, dtype=int)


def run_pareto_sweep(spec: SweepSpec, params: TwinParams = DEFAULT_PARAMS) -> dict:
    started = time.perf_counter()
    rack = params.rack
    flow_grid, r_grid, supply_grid = np.meshgrid(
        np.asarray(spec.flows_lpm, float), np.asarray(spec.r_scales, float), np.asarray(spec.supply_temps_c, float),
        indexing="ij",
    )
    flow_lpm, r_scale, t_supply = flow_grid.ravel(), r_grid.ravel(), supply_grid.ravel()
    n_points = flow_lpm.size

    mass_flow = PG30.density(t_supply) * flow_lpm / LPM_PER_M3_S
    capacity = mass_flow * PG30.specific_heat(t_supply)
    eps = 1.0 - np.exp(-np.asarray(rack_conductance(flow_lpm, rack, r_scale)) / capacity)
    chip_capacity = rack_heat_capacity(rack)
    return_capacity = (
        float(PG30.density(params.hydraulics.t_ref_c)) * rack.return_volume_l / 1000.0 * PG30.specific_heat(t_supply)
        + rack.return_metal_heat_capacity_j_per_k
    )

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        t_chip, t_return = y[:n_points], y[n_points:]
        q_it = _load_profile(spec, np.asarray(t)) * throttle_fraction(t_chip, rack)
        q_cold_plate = eps * capacity * (t_chip - t_supply)
        return np.concatenate([
            (q_it - q_cold_plate) / chip_capacity,
            (capacity * (t_supply - t_return) + q_cold_plate) / return_capacity,
        ])

    base_w = spec.base_load_kw * 1e3
    y0 = np.concatenate([t_supply + base_w / (eps * capacity), t_supply + base_w / capacity])
    sample_times = np.arange(0.0, spec.duration_s + 1e-9, 2.0)
    solution = solve_ivp(rhs, (0.0, spec.duration_s), y0, method="RK45", t_eval=sample_times, rtol=1e-6, atol=1e-4)
    if not solution.success:
        raise RuntimeError(f"Pareto sweep integration failed: {solution.message}")
    peak_t_chip = solution.y[:n_points].max(axis=1)

    # pumping power at the burst operating point (mean loop temperature ~ supply + half the rise)
    flow_m3_s = flow_lpm / LPM_PER_M3_S
    t_mean = t_supply + 0.5 * spec.burst_kw * 1e3 / capacity
    dp = np.asarray(tcs_pressure_drop(flow_m3_s, t_mean, params.hydraulics, r_scale).total_pa)
    speed = speed_for_flow(flow_m3_s, 1.0, t_mean, params.hydraulics, params.pump, r_scale)
    pump_shaft = flow_m3_s * dp / hydraulic_efficiency(flow_m3_s, np.minimum(speed, 1.0), 1.0, params.pump)
    pump_kw = pump_shaft / motor_vfd_efficiency(np.minimum(speed, 1.0), params.pump) / 1e3
    reachable = speed <= params.pump.max_speed

    # facility plant power along the profile for each supply temperature
    load_w = _load_profile(spec, sample_times)
    facility_flow = params.facility.water_flow_kg_s
    cw = facility_flow * WATER.specific_heat_j_per_kg_k
    t_wb = float(wet_bulb_stull(spec.ambient_c, spec.rh_pct))
    plant_kw = np.empty(n_points)
    for t_sup in np.unique(t_supply):
        t_facility = t_sup - spec.plant_approach_k
        plant = facility_plant(t_facility + load_w / cw, t_facility, spec.ambient_c, t_wb, facility_flow, params)
        plant_kw[t_supply == t_sup] = float(np.mean(plant.fan_power_w + plant.chiller_power_w)) / 1e3
    fws_kw = facility_pump_power(params.facility)[1] / 1e3
    cooling_kw = pump_kw + plant_kw + fws_kw

    feasible = reachable & (peak_t_chip <= rack.t_throttle_c)
    front = pareto_front(cooling_kw, peak_t_chip, feasible)
    knee = None
    if front.size:
        norm_cost = (cooling_kw[front] - cooling_kw[front].min()) / max(np.ptp(cooling_kw[front]), 1e-9)
        norm_peak = (peak_t_chip[front] - peak_t_chip[front].min()) / max(np.ptp(peak_t_chip[front]), 1e-9)
        knee = int(front[np.argmin(np.hypot(norm_cost, norm_peak))])

    max_flow_by_r = {
        float(r): round(LPM_PER_M3_S * solve_operating_point(1.0, 1.0, 40.0, params.hydraulics, params.pump, r), 1)
        for r in spec.r_scales
    }
    elapsed = time.perf_counter() - started
    logger.info("Pareto sweep: %d design points in %.2f s, %d on the front", n_points, elapsed, front.size)
    return {
        "points": [
            {
                "flow_lpm": round(float(flow_lpm[i]), 1),
                "r_scale": round(float(r_scale[i]), 3),
                "supply_c": round(float(t_supply[i]), 1),
                "peak_t_chip_c": round(float(peak_t_chip[i]), 2),
                "cooling_kw": round(float(cooling_kw[i]), 3),
                "pump_kw": round(float(pump_kw[i]), 3),
                "dp_bar": round(float(dp[i]) / 1e5, 3),
                "feasible": bool(feasible[i]),
            }
            for i in range(n_points)
        ],
        "frontier": front.tolist(),
        "knee": knee,
        "t_limit_c": rack.t_throttle_c,
        "max_flow_by_r_scale": max_flow_by_r,
        "n_points": n_points,
        "compute_s": round(elapsed, 3),
    }
