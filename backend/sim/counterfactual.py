"""Headless what-if runs used by the copilot: same scenario with and without the faults, per controller."""

import copy
import logging
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache

import numpy as np

from control.baseline import BaselineSupervisor
from control.mpc import MpcConfig, MpcSupervisor
from physics.params import DEFAULT_PARAMS, TwinParams
from sim.closed_loop import ClosedLoopPlant
from sim.scenario import Scenario

logger = logging.getLogger(__name__)

SERIES_EVERY_S = 10.0
# looser tolerances and a slower MPC period keep a 4-run comparison within a few seconds
HEADLESS_RTOL = 1e-4
HEADLESS_MPC = MpcConfig(period_s=20.0)


@dataclass(frozen=True)
class CounterfactualSpec:
    burst_level_kw: float = 150.0
    base_load_kw: float = 85.0
    burst_at_s: float = 60.0
    duration_s: float = 600.0
    pump_efficiency_drop_pct: float = 0.0
    hx_fouling_pct: float = 0.0
    # blocked share of the cold-plate micro-channels on one tray (tray 12 of 18)
    cold_plate_blockage_pct: float = 0.0
    # aged thermal interface on every package: extra die-to-plate resistance, %
    tim_degradation_pct: float = 0.0
    ambient_c: float = 22.0
    rh_pct: float = 50.0
    heatwave: bool = False
    controllers: tuple[str, ...] = field(default=("baseline", "mpc"))

    @property
    def has_faults(self) -> bool:
        return any(value > 0.0 for value in (
            self.pump_efficiency_drop_pct, self.hx_fouling_pct, self.cold_plate_blockage_pct, self.tim_degradation_pct
        ))


def _new_plant(controller: str, params: TwinParams) -> ClosedLoopPlant:
    if controller == "baseline":
        return ClosedLoopPlant(params, BaselineSupervisor(), rtol=HEADLESS_RTOL)
    if controller == "mpc":
        return ClosedLoopPlant(params, MpcSupervisor(params, HEADLESS_MPC), rtol=HEADLESS_RTOL)
    raise ValueError(f"unknown controller: {controller}")


@lru_cache(maxsize=32)
def _settled_plant(controller: str, base_load_kw: float, ambient_c: float, rh_pct: float) -> ClosedLoopPlant:
    plant = _new_plant(controller, DEFAULT_PARAMS)
    plant.initialise(Scenario(base_load_kw, ambient_c, rh_pct), warmup_s=400.0)
    return plant


def _scenario(spec: CounterfactualSpec, with_faults: bool) -> Scenario:
    scenario = Scenario(spec.base_load_kw, spec.ambient_c, spec.rh_pct)
    # the job scheduler knows the burst from t = 0, exactly as in the live twin
    scenario.schedule_burst(0.0, level_kw=spec.burst_level_kw, lead_s=spec.burst_at_s, duration_s=spec.duration_s)
    if spec.heatwave:
        scenario.start_heatwave(0.0, ramp_s=60.0)
    if with_faults:
        scenario.pump_health = max(1.0 - spec.pump_efficiency_drop_pct / 100.0, 0.2)
        scenario.hx_fouling = spec.hx_fouling_pct / 100.0
        if spec.cold_plate_blockage_pct > 0.0:
            scenario.block_cold_plate(spec.cold_plate_blockage_pct / 100.0)
        scenario.tim_degradation = spec.tim_degradation_pct / 100.0
    return scenario


def _run_one(controller: str, spec: CounterfactualSpec, with_faults: bool) -> dict:
    plant = copy.deepcopy(_settled_plant(controller, spec.base_load_kw, spec.ambient_c, spec.rh_pct))
    scenario = _scenario(spec, with_faults)
    series: dict[str, list[float]] = {"t_s": [], "t_chip": [], "cooling_kw": [], "flow_lpm": [], "t_supply": []}
    min_flow_ratio = 1.0
    peak_hotspot_k = 0.0
    for _ in range(int(spec.duration_s / plant.control_dt_s)):
        plant.step(scenario)
        chip = plant.temperatures.chip_c
        peak_hotspot_k = max(peak_hotspot_k, float(chip.max() - np.median(chip)))
        telemetry_due = plant.t_s % SERIES_EVERY_S < plant.control_dt_s
        if plant.setpoints.pump_mode == "flow" and plant.setpoints.flow_lpm > 1.0:
            min_flow_ratio = min(min_flow_ratio, plant.flow_m3_s * 60_000.0 / plant.setpoints.flow_lpm)
        if telemetry_due:
            tel = plant.telemetry(include_plan=False)
            series["t_s"].append(round(plant.t_s, 1))
            series["t_chip"].append(tel["t_chip"])
            series["cooling_kw"].append(tel["cooling_kw"])
            series["flow_lpm"].append(tel["flow_lpm"])
            series["t_supply"].append(tel["t_supply"])

    totals = plant.totals
    return {
        "peak_t_chip_c": round(totals.peak_t_chip_c, 2),
        "min_margin_k": round(totals.min_margin_k, 2),
        "throttle_s": round(totals.throttle_s, 1),
        "lost_compute_kwh": round(totals.lost_compute_kwh, 4),
        "average_cooling_kw": round(totals.cooling_kwh / (totals.sim_s / 3600.0), 3),
        "average_ppue": round(totals.average_ppue, 5),
        "pump_kwh": round(totals.pump_kwh, 4),
        "heat_recovered_kwh": round(totals.heat_recovered_kwh, 3),
        "water_l": round(totals.water_l, 2),
        "cost": round(totals.cost, 4),
        "final_flow_lpm": round(plant.flow_m3_s * 60_000.0, 1),
        "final_pump_speed": round(plant.pump_speed, 3),
        "worst_flow_delivery_pct": round(100.0 * min_flow_ratio, 1),
        "fouling_estimate": round(plant.fdd.hx_fouling_estimate, 3),
        "pump_health_estimate": round(plant.fdd.pump_health_estimate, 3),
        "peak_hotspot_k": round(peak_hotspot_k, 2),
        "hottest_tray": int(np.argmax(plant.temperatures.chip_c)) + 1,
        "learning": _learning_summary(plant),
        "series": series,
    }


def _learning_summary(plant: ClosedLoopPlant) -> dict | None:
    if not isinstance(plant.supervisor, MpcSupervisor):
        return None
    plan = plant.supervisor.last_plan
    return plant.supervisor.residual.status().to_dict() | {
        "correction_k": round(plan.learned_correction_k, 2) if plan else 0.0,
    }


def run_counterfactual(spec: CounterfactualSpec) -> dict:
    started = time.perf_counter()
    results: dict[str, dict] = {}
    for controller in spec.controllers:
        faulted = _run_one(controller, spec, with_faults=True)
        nominal = _run_one(controller, spec, with_faults=False) if spec.has_faults else None
        results[controller] = {"faulted": faulted, "nominal": nominal}
    elapsed = time.perf_counter() - started
    logger.info("counterfactual %s finished in %.2f s", spec, elapsed)
    return {"spec": asdict(spec), "results": results, "compute_s": round(elapsed, 2)}
