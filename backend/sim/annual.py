"""Annual evaluation: a typical Warsaw year, hour by hour, at steady state.

The live twin shows minutes; whether a cooling strategy pays off is decided over a year of weather
and load. Each of the 8760 hours is evaluated at steady state (the loop's time constants are
minutes, far below an hour) for two policies:

* baseline: the PID rules of the live twin, 32 °C supply, 3 bar loop Δp, plant at 28 °C; where the
  CDU cannot move the full load at 32 °C the supply floats up until it can, as it does live;
* MPC: the cheapest steady operating point on a supply-temperature x flow grid that keeps the
  hottest tray 5 K below throttling, the return below 58 °C, and the CDU and plant within their
  capacity. This is the operating point the MPC converges to when nothing changes, so it is the
  right yardstick for annual energy; it does not include transient effects.

IT load: 85 kW inference base with a small daytime swing, and 150 kW while a training job runs.
Jobs are a seeded alternating renewal process (4-36 h on, exponential off) tuned to a training
share of the hours.
"""

import logging
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np

from physics.cold_plate import cold_plate_effectiveness, tray_conductance
from physics.heat_exchanger import cdu_hx_ua, counterflow_duty
from physics.hydraulics import hydraulic_efficiency, motor_vfd_efficiency, speed_for_flow, tcs_pressure_drop
from physics.manifold import tray_flow_fractions
from physics.params import DEFAULT_PARAMS, LPM_PER_M3_S, PA_PER_BAR, TwinParams
from physics.plant import DH_MODES, facility_plant, facility_pump_power
from physics.properties import PG30, WATER
from sim.climate import DAYS_IN_MONTH, HOURS_PER_YEAR, warsaw_typical_year

logger = logging.getLogger(__name__)

BASE_LOAD_W = 85e3
TRAINING_LOAD_W = 150e3
SUPPLY_GRID_C = np.arange(26.0, 44.5, 1.0)
FLOW_GRID_LPM = np.arange(100.0, 335.0, 10.0)
MIN_MARGIN_K = 5.0
MAX_RETURN_C = 58.0
BASELINE_SUPPLY_C = 32.0
BASELINE_DP_BAR = 3.0
BASELINE_APPROACH_K = 4.0
MPC_APPROACH_K = 3.0
CHUNK_HOURS = 438  # 20 chunks: keeps the hours x 456-point grid arrays around 2e5 elements


@dataclass(frozen=True)
class AnnualSpec:
    dh_mode: str = "direct"
    training_share: float = 0.4
    seed: int = 2026


def it_load_profile(training_share: float, seed: int) -> np.ndarray:
    """Hourly IT power: inference base with a daytime swing, 150 kW while a training job runs."""
    rng = np.random.default_rng(seed + 1)
    hours = np.arange(HOURS_PER_YEAR)
    training = np.zeros(HOURS_PER_YEAR, dtype=bool)
    if training_share > 0.0:
        mean_on_h = 20.0
        mean_off_h = mean_on_h * (1.0 - training_share) / max(training_share, 1e-3)
        t = rng.exponential(mean_off_h)
        while t < HOURS_PER_YEAR:
            duration = rng.uniform(4.0, 36.0)
            training[int(t):int(t + duration)] = True
            t += duration + rng.exponential(mean_off_h)
    base = BASE_LOAD_W * (1.0 + 0.04 * np.cos(2.0 * np.pi * (hours % 24 - 14.0) / 24.0))
    return np.where(training, TRAINING_LOAD_W, base)


def _starved_share(flow_lpm: np.ndarray, params: TwinParams) -> np.ndarray:
    """Flow share of the most starved tray of a clean rack, per flow value."""
    unique = np.unique(np.round(flow_lpm))
    shares = {value: float(tray_flow_fractions(params, value, 38.0).min()) for value in unique}
    return np.vectorize(shares.__getitem__)(np.round(flow_lpm))


def steady_operating_points(
    supply_c: np.ndarray,
    flow_lpm: np.ndarray,
    plant_setpoint_c: float | np.ndarray,
    it_w: np.ndarray,
    t_db_c: np.ndarray,
    t_wb_c: np.ndarray,
    params: TwinParams,
    dh_mode: str,
) -> dict[str, np.ndarray]:
    """Steady state of rack + CDU + plant for broadcastable arrays of operating points and hours."""
    rack, economics = params.rack, params.economics
    supply = np.asarray(supply_c, dtype=float)
    flow_lpm = np.asarray(flow_lpm, dtype=float)
    flow = flow_lpm / LPM_PER_M3_S
    mass_flow = PG30.density(supply) * flow
    capacity_rate = mass_flow * PG30.specific_heat(supply)
    t_return = supply + it_w / capacity_rate

    # pump at the speed the flow needs; above full speed the point does not exist
    t_mean = 0.5 * (supply + t_return)
    speed = speed_for_flow(flow, 1.0, t_mean, params.hydraulics, params.pump)
    loop_dp = tcs_pressure_drop(flow, t_mean, params.hydraulics).total_pa
    shaft = flow * loop_dp / hydraulic_efficiency(flow, speed, 1.0, params.pump)
    pump_electrical = shaft / motor_vfd_efficiency(speed, params.pump)

    # hottest tray of a clean rack: the most starved one
    share = _starved_share(np.broadcast_to(flow_lpm, np.broadcast(supply, flow_lpm).shape), params)
    tray_rate = capacity_rate * share
    conductance = tray_conductance(flow_lpm * share, rack)
    epsilon = cold_plate_effectiveness(conductance, tray_rate)
    t_chip = supply + (it_w / rack.n_trays) / (epsilon * tray_rate)

    # CDU at full valve must be able to move the heat; the plant must hold its setpoint
    facility_flow = params.facility.water_flow_kg_s
    cw = facility_flow * WATER.specific_heat_j_per_kg_k
    q_hx = it_w + shaft
    t_fws = np.asarray(plant_setpoint_c, dtype=float)
    ua = cdu_hx_ua(mass_flow, facility_flow, t_return, t_fws, params.cdu_hx)
    q_max, _ = counterflow_duty(ua, capacity_rate * PG30.specific_heat(t_return) / PG30.specific_heat(supply), cw,
                                t_return, t_fws)
    plant = facility_plant(t_fws + q_hx / cw, t_fws, t_db_c, t_wb_c, facility_flow, params, dh_mode)
    _, fws_electrical = facility_pump_power(params.facility)

    cooling = pump_electrical + fws_electrical + plant.fan_power_w + plant.chiller_power_w
    heat_price = economics.high_grade_heat_price_per_kwh if dh_mode == "booster" else economics.heat_price_per_kwh
    cost = (
        (it_w + cooling + plant.heat_pump_power_w) / 1000.0 * economics.electricity_price_per_kwh
        + plant.water_l_per_h / 1000.0 * economics.water_price_per_m3
        - plant.heat_delivered_w / 1000.0 * heat_price
    )
    co2 = (
        (it_w + cooling + plant.heat_pump_power_w) / 1000.0 * economics.grid_co2_kg_per_kwh
        - plant.heat_delivered_w / 1000.0 * economics.displaced_heat_co2_kg_per_kwh
    )
    cdu_ok = q_hx <= q_max
    feasible = (speed <= 1.0) & cdu_ok & (plant.t_outlet_c <= t_fws + 0.05)
    return {
        "feasible": feasible,
        "cdu_ok": cdu_ok,
        "q_hx_w": q_hx,
        "rejected_w": plant.rejected_w,
        "t_chip_c": t_chip,
        "margin_k": rack.t_throttle_c - t_chip,
        "t_return_c": t_return,
        "pump_w": pump_electrical,
        "fws_pump_w": np.broadcast_to(fws_electrical, np.shape(cooling)),
        "fan_w": plant.fan_power_w,
        "chiller_w": plant.chiller_power_w,
        "cooling_w": cooling,
        "heat_sold_w": plant.heat_delivered_w,
        "heat_pump_w": plant.heat_pump_power_w,
        "water_l_per_h": plant.water_l_per_h,
        "adiabatic": plant.adiabatic_active,
        "cost_per_h": cost,
        "co2_kg_per_h": co2,
    }


def _baseline_flow_lpm(t_mean_c: np.ndarray, params: TwinParams) -> np.ndarray:
    """Flow at which the loop drops the baseline's 3 bar (bisection, vectorised over hours)."""
    low, high = np.full_like(t_mean_c, 50.0), np.full_like(t_mean_c, 600.0)
    for _ in range(40):
        middle = 0.5 * (low + high)
        too_much = tcs_pressure_drop(middle / LPM_PER_M3_S, t_mean_c, params.hydraulics).total_pa > (
            BASELINE_DP_BAR * PA_PER_BAR
        )
        high = np.where(too_much, middle, high)
        low = np.where(too_much, low, middle)
    return 0.5 * (low + high)


def _pick(points: dict[str, np.ndarray], index: np.ndarray) -> dict[str, np.ndarray]:
    rows = np.arange(len(index))
    return {name: np.asarray(values)[rows, index] for name, values in points.items()}


def _summarise(hourly: dict[str, np.ndarray], it_w: np.ndarray, month: np.ndarray) -> dict:
    def kwh(values: np.ndarray) -> float:
        return float(np.sum(values)) / 1000.0  # one hour per sample

    it_kwh = kwh(it_w)
    cooling_kwh = kwh(hourly["cooling_w"])
    heat_kwh = kwh(hourly["heat_sold_w"])
    heat_pump_kwh = kwh(hourly["heat_pump_w"])
    water_l = float(np.sum(hourly["water_l_per_h"]))
    totals = {
        "it_mwh": it_kwh / 1000.0,
        "cooling_mwh": cooling_kwh / 1000.0,
        "pump_mwh": kwh(hourly["pump_w"] + hourly["fws_pump_w"]) / 1000.0,
        "fan_mwh": kwh(hourly["fan_w"]) / 1000.0,
        "chiller_mwh": kwh(hourly["chiller_w"]) / 1000.0,
        "heat_sold_mwh": heat_kwh / 1000.0,
        "heat_pump_mwh": heat_pump_kwh / 1000.0,
        "water_m3": water_l / 1000.0,
        "cost_k": float(np.sum(hourly["cost_per_h"])) / 1000.0,
        "co2_t": float(np.sum(hourly["co2_kg_per_h"])) / 1000.0,
        "ppue": (it_kwh + cooling_kwh) / it_kwh,
        "wue_l_per_kwh": water_l / it_kwh,
        "ere": (it_kwh + cooling_kwh + heat_pump_kwh - heat_kwh) / it_kwh,
        "chiller_hours": int(np.count_nonzero(hourly["chiller_w"] > 1.0)),
        "adiabatic_hours": int(np.count_nonzero(hourly["adiabatic"])),
        "unmet_hours": int(np.count_nonzero(~hourly["feasible"])),
        "min_margin_k": float(np.min(hourly["margin_k"])),
    }
    by_month = {
        "cooling_mwh": np.bincount(month - 1, hourly["cooling_w"]) / 1e6,
        "heat_sold_mwh": np.bincount(month - 1, hourly["heat_sold_w"]) / 1e6,
        "cost_k": np.bincount(month - 1, hourly["cost_per_h"]) / 1e3,
        "ppue": 1.0 + np.bincount(month - 1, hourly["cooling_w"]) / np.bincount(month - 1, it_w),
    }
    daily = {
        "cooling_kwh": hourly["cooling_w"].reshape(365, 24).sum(axis=1) / 1000.0,
        "supply_c": hourly["supply_c"].reshape(365, 24).mean(axis=1),
    }
    # duration curve: hourly supply temperature sorted warmest first, every 24th hour (365 points)
    supply_duration = np.sort(hourly["supply_c"])[::-1][::24]
    return {
        "totals": {name: round(value, 4) if isinstance(value, float) else value for name, value in totals.items()},
        "monthly": {name: np.round(values, 4).tolist() for name, values in by_month.items()},
        "daily": {name: np.round(values, 3).tolist() for name, values in daily.items()},
        "supply_duration_c": np.round(supply_duration, 2).tolist(),
    }


@lru_cache(maxsize=16)
def run_annual(spec: AnnualSpec, params: TwinParams = DEFAULT_PARAMS) -> dict:
    if spec.dh_mode not in DH_MODES:
        raise ValueError(f"unknown district-heating mode {spec.dh_mode!r}")
    year = warsaw_typical_year(spec.seed)
    it_w = it_load_profile(spec.training_share, spec.seed)

    # baseline: fixed setpoints, one point per hour
    flow_estimate = np.full(HOURS_PER_YEAR, 300.0)
    t_mean = BASELINE_SUPPLY_C + it_w / (PG30.density(BASELINE_SUPPLY_C) * flow_estimate / LPM_PER_M3_S
                                         * PG30.specific_heat(BASELINE_SUPPLY_C)) / 2.0
    baseline_flow = _baseline_flow_lpm(t_mean, params)
    baseline_supply = np.full(HOURS_PER_YEAR, BASELINE_SUPPLY_C)
    for _ in range(100):
        baseline = steady_operating_points(
            baseline_supply, baseline_flow, BASELINE_SUPPLY_C - BASELINE_APPROACH_K,
            it_w, year.t_dry_bulb_c, year.t_wet_bulb_c, params, spec.dh_mode,
        )
        short = ~baseline["cdu_ok"]
        if not short.any():
            break
        # valve wide open and still short: the supply settles warmer until the CDU keeps up
        baseline_supply = np.where(short, baseline_supply + 0.05, baseline_supply)
    baseline = {name: np.broadcast_to(values, (HOURS_PER_YEAR,)) for name, values in baseline.items()}
    baseline["supply_c"] = baseline_supply
    baseline["flow_lpm"] = baseline_flow

    # MPC steady optimum: cheapest feasible grid point for every hour
    supply_grid, flow_grid = (grid.ravel() for grid in np.meshgrid(SUPPLY_GRID_C, FLOW_GRID_LPM, indexing="ij"))
    chosen: dict[str, list[np.ndarray]] = {}
    for start in range(0, HOURS_PER_YEAR, CHUNK_HOURS):
        hours = slice(start, start + CHUNK_HOURS)
        points = steady_operating_points(
            supply_grid[None, :], flow_grid[None, :], supply_grid[None, :] - MPC_APPROACH_K, it_w[hours, None],
            year.t_dry_bulb_c[hours, None], year.t_wet_bulb_c[hours, None], params, spec.dh_mode,
        )
        allowed = points["feasible"] & (points["margin_k"] >= MIN_MARGIN_K) & (points["t_return_c"] <= MAX_RETURN_C)
        index = np.argmin(np.where(allowed, points["cost_per_h"], np.inf), axis=1)
        points = {name: np.broadcast_to(values, allowed.shape) for name, values in points.items()}
        picked = _pick(points, index)
        picked["feasible"] = allowed[np.arange(len(index)), index]
        picked["supply_c"] = supply_grid[index]
        picked["flow_lpm"] = flow_grid[index]
        for name, values in picked.items():
            chosen.setdefault(name, []).append(values)
    mpc = {name: np.concatenate(values) for name, values in chosen.items()}
    if not np.all(mpc["feasible"]):
        logger.warning("annual MPC: %d hours without a feasible grid point", np.count_nonzero(~mpc["feasible"]))

    month = year.month
    baseline_summary = _summarise(baseline, it_w, month)
    mpc_summary = _summarise(mpc, it_w, month)
    result = {
        "spec": asdict(spec),
        "climate": {
            "monthly_mean_c": [round(float(year.t_dry_bulb_c[month == m].mean()), 2) for m in range(1, 13)],
            "daily_mean_c": np.round(year.t_dry_bulb_c.reshape(365, 24).mean(axis=1), 2).tolist(),
            "min_c": round(float(year.t_dry_bulb_c.min()), 1),
            "max_c": round(float(year.t_dry_bulb_c.max()), 1),
        },
        "training_hours": int(np.count_nonzero(it_w >= TRAINING_LOAD_W)),
        "days_in_month": DAYS_IN_MONTH.tolist(),
        "baseline": baseline_summary,
        "mpc": mpc_summary,
    }
    b, m = baseline_summary["totals"], mpc_summary["totals"]
    result["summary"] = {
        "cooling_energy_saving_pct": round(100.0 * (1.0 - m["cooling_mwh"] / b["cooling_mwh"]), 1),
        "cost_saving_k": round(b["cost_k"] - m["cost_k"], 2),
        "co2_saving_t": round(b["co2_t"] - m["co2_t"], 2),
    }
    return result
