"""One controlled cooling plant: supervisor -> regulatory loops -> pump curve -> RK45 physics.

Sequence per control interval (1 s by default), as on a real PLC scan:
measure -> fault detection -> supervisor setpoints -> PI outputs -> hydraulic operating point
-> integrate the physics with the outputs held -> KPIs and running totals.
"""

import logging
from dataclasses import dataclass, fields
from typing import Protocol, SupportsFloat

import numpy as np
from scipy.optimize import brentq

from control.regulatory import Measurements, RegulatoryLayer, Setpoints
from control.supervisor import SupervisorContext
from physics.cold_plate import steady_junction_temperature
from physics.hydraulics import PumpPower, pump_power, solve_operating_point, speed_for_flow, tcs_pressure_drop
from physics.kpis import CoolingPower, Kpis, compute_kpis
from physics.loop_model import LoopAlgebraics, LoopInputs, LoopModel, LoopTemperatures
from physics.manifold import tray_flow_fractions
from physics.params import LPM_PER_M3_S, PA_PER_BAR, TwinParams
from physics.properties import PG30
from sim.fdd import FaultDetector, FddSignals
from sim.scenario import Scenario

logger = logging.getLogger(__name__)


class Supervisor(Protocol):
    name: str
    label: str

    def initial_setpoints(self) -> Setpoints: ...

    def update(self, measured: Measurements, context: SupervisorContext) -> Setpoints: ...

    def describe(self) -> dict: ...


@dataclass
class RunningTotals:
    sim_s: float = 0.0
    it_kwh: float = 0.0
    cooling_kwh: float = 0.0
    pump_kwh: float = 0.0
    chiller_kwh: float = 0.0
    fan_kwh: float = 0.0
    heat_recovered_kwh: float = 0.0
    heat_pump_kwh: float = 0.0
    water_l: float = 0.0
    cost: float = 0.0
    co2_kg: float = 0.0
    throttle_s: float = 0.0
    lost_compute_kwh: float = 0.0
    peak_t_chip_c: float = -1e9
    min_margin_k: float = 1e9

    @property
    def average_ppue(self) -> float:
        return (self.it_kwh + self.cooling_kwh) / self.it_kwh if self.it_kwh > 0.0 else 1.0

    def to_dict(self) -> dict:
        data = {f.name: round(getattr(self, f.name), 4) for f in fields(self)}
        data["average_ppue"] = round(self.average_ppue, 5)
        return data


def _rounded(value: SupportsFloat, digits: int = 3) -> float:
    return round(float(value), digits)


class ClosedLoopPlant:
    def __init__(self, params: TwinParams, supervisor: Supervisor, control_dt_s: float = 1.0, rtol: float = 1e-6):
        self.params = params
        self.supervisor = supervisor
        self.control_dt_s = control_dt_s
        self.model = LoopModel(params, rtol=rtol)
        self.fdd = FaultDetector(params, supervisor.name)
        self.totals = RunningTotals()
        self.t_s = 0.0
        self.state = self.model.initial_state(0.0, 0.0, 0.0, 0.0)
        self.regulatory: RegulatoryLayer | None = None
        self.setpoints: Setpoints = supervisor.initial_setpoints()
        self.inputs: LoopInputs | None = None
        self.alg: LoopAlgebraics | None = None
        self.kpis: Kpis | None = None
        self.pump: PumpPower | None = None
        self.pump_speed = 0.7
        self.valve_position = 0.8
        self.flow_m3_s = 0.0
        self.dp_pa = 0.0

    # --- start-up ---------------------------------------------------------------------------
    def initialise(self, scenario: Scenario, warmup_s: float = 600.0) -> None:
        """Start near the steady state of the t = 0 conditions, then settle the loops."""
        params = self.params
        setpoints = self.supervisor.initial_setpoints()
        t_db, _, t_wb = scenario.ambient(0.0)
        load_w = scenario.it_demand_w(0.0)
        health = scenario.pump_health

        flow = self._initial_flow(setpoints, health)
        speed = float(np.clip(speed_for_flow(flow, health, setpoints.supply_c + 5.0, params.hydraulics, params.pump),
                              params.pump.min_speed, params.pump.max_speed))
        mass_flow = float(PG30.density(setpoints.supply_c)) * flow
        cp = float(PG30.specific_heat(setpoints.supply_c))
        t_return = setpoints.supply_c + load_w / (mass_flow * cp)
        t_chip = float(steady_junction_temperature(load_w, setpoints.supply_c, mass_flow, cp,
                                                   flow * LPM_PER_M3_S, params.rack))

        self.state = self.model.initial_state(t_chip, t_return, setpoints.supply_c, setpoints.plant_supply_c)
        self.pump_speed, self.valve_position, self.flow_m3_s = speed, 0.8, flow
        self.dp_pa = float(tcs_pressure_drop(flow, setpoints.supply_c + 5.0, params.hydraulics).total_pa)
        self.pump = pump_power(flow, self.dp_pa, speed, health, params.pump)
        self.regulatory = RegulatoryLayer(params, self.valve_position, speed)
        self.inputs = LoopInputs(load_w, flow, self.valve_position, setpoints.plant_supply_c, t_db, t_wb,
                                 self.pump.shaft_w, scenario.hx_fouling)
        self.alg = self.model.algebraics(self.state, self.inputs)

        initialise_supervisor = getattr(self.supervisor, "initialise", None)
        hold_plan_until = getattr(self.supervisor, "hold_plan_until", None)
        if initialise_supervisor is not None:
            initialise_supervisor(self._measurements(), self._context(scenario, 0.0))
        if hold_plan_until is not None:
            # the steady optimum is already applied; re-planning while settling is wasted CPU
            hold_plan_until(warmup_s + 1.0)

        for _ in range(int(warmup_s / self.control_dt_s)):
            self.step(scenario, scenario_time_s=0.0)

        self.t_s = 0.0
        self.totals = RunningTotals()
        self.fdd.forget_events()
        if hold_plan_until is not None:
            hold_plan_until(0.0)

    def _initial_flow(self, setpoints: Setpoints, health: float) -> float:
        params = self.params
        if setpoints.pump_mode == "flow":
            return setpoints.flow_lpm / LPM_PER_M3_S
        target_pa = setpoints.dp_bar * PA_PER_BAR
        max_flow = solve_operating_point(params.pump.max_speed, health, setpoints.supply_c + 5.0,
                                         params.hydraulics, params.pump)
        system_at_max = float(tcs_pressure_drop(max_flow, setpoints.supply_c + 5.0, params.hydraulics).total_pa)
        if system_at_max <= target_pa:
            return max_flow
        return float(brentq(
            lambda f: float(tcs_pressure_drop(f, setpoints.supply_c + 5.0, params.hydraulics).total_pa) - target_pa,
            1e-6, max_flow,
        ))

    # --- one control interval ---------------------------------------------------------------
    def step(self, scenario: Scenario, scenario_time_s: float | None = None) -> list[dict]:
        assert self.regulatory is not None and self.alg is not None
        params = self.params
        dt = self.control_dt_s
        t_scenario = self.t_s if scenario_time_s is None else scenario_time_s
        t_db, _, t_wb = scenario.ambient(t_scenario)

        measured = self._measurements()
        self.setpoints = self.supervisor.update(measured, self._context(scenario, t_scenario))
        actuation = self.regulatory.update(measured, self.setpoints, dt)

        health = scenario.pump_health
        temps = self.temperatures
        t_mean = 0.5 * (temps.return_c + temps.supply_c)
        self.pump_speed = actuation.pump_speed
        self.valve_position = actuation.valve_position
        self.flow_m3_s = solve_operating_point(self.pump_speed, health, t_mean, params.hydraulics, params.pump)
        self.dp_pa = float(tcs_pressure_drop(self.flow_m3_s, t_mean, params.hydraulics).total_pa)
        self.pump = pump_power(self.flow_m3_s, self.dp_pa, self.pump_speed, health, params.pump)
        blockage = scenario.tray_blockage(params.rack.n_trays)
        tray_shares = tray_flow_fractions(
            params, self.flow_m3_s * LPM_PER_M3_S, t_mean, scenario.manifold_layout, blockage
        )

        self.inputs = LoopInputs(
            it_demand_w=scenario.it_demand_w(t_scenario),
            flow_m3_s=self.flow_m3_s,
            valve_position=self.valve_position,
            plant_setpoint_c=actuation.plant_setpoint_c,
            t_dry_bulb_c=t_db,
            t_wet_bulb_c=t_wb,
            tcs_pump_shaft_w=self.pump.shaft_w,
            hx_fouling=scenario.hx_fouling,
            tray_flow_fractions=tray_shares,
            tray_blockage=np.asarray(blockage),
            conduction_scale=1.0 + scenario.tim_degradation,
            dh_mode=scenario.dh_mode,
        )
        self.state = self.model.integrate(self.state, dt, self.inputs)
        self.t_s += dt
        self.alg = self.model.algebraics(self.state, self.inputs)
        self.kpis = self._compute_kpis()
        self._accumulate(dt)
        return self.fdd.update(self.t_s, dt, self._fdd_signals())

    def _context(self, scenario: Scenario, t_scenario: float) -> SupervisorContext:
        t_db, _, t_wb = scenario.ambient(t_scenario)
        offset = t_scenario - self.t_s
        return SupervisorContext(
            t_s=self.t_s,
            dt_s=self.control_dt_s,
            t_dry_bulb_c=t_db,
            t_wet_bulb_c=t_wb,
            load_forecast=lambda times: scenario.planned_it_power_w(np.asarray(times) + offset),
            estimates=self.fdd.estimates(),
            dh_mode=scenario.dh_mode,
        )

    @property
    def temperatures(self) -> LoopTemperatures:
        return self.model.temperatures(self.state)

    def _measurements(self) -> Measurements:
        assert self.alg is not None
        temps = self.temperatures
        return Measurements(
            t_s=self.t_s,
            # every accelerator reports its own junction temperature; protection works on the hottest
            t_chip_c=temps.chip_max_c,
            t_chip_mean_c=temps.chip_mean_c,
            t_return_c=temps.return_c,
            t_supply_c=temps.supply_c,
            t_facility_c=temps.facility_c,
            t_facility_return_c=self.alg.t_facility_return_c,
            flow_lpm=self.flow_m3_s * LPM_PER_M3_S,
            dp_bar=self.dp_pa / PA_PER_BAR,
            pump_speed=self.pump_speed,
            valve_position=self.valve_position,
            it_power_w=self.alg.it_power_w,
            q_hx_w=self.alg.q_hx_w,
            throttle=self.alg.throttle,
        )

    def _cooling_power(self) -> CoolingPower:
        assert self.alg is not None and self.pump is not None
        plant = self.alg.plant
        return CoolingPower(
            tcs_pump_w=self.pump.electrical_w,
            fws_pump_w=self.model.fws_pump_electrical_w,
            fan_w=float(plant.fan_power_w),
            chiller_w=float(plant.chiller_power_w),
        )

    def _compute_kpis(self) -> Kpis:
        assert self.alg is not None and self.inputs is not None
        return compute_kpis(
            it_power_w=self.alg.it_power_w,
            cooling=self._cooling_power(),
            recovered_heat_w=float(self.alg.plant.heat_delivered_w),
            water_l_per_h=float(self.alg.plant.water_l_per_h),
            t_chip_c=self.temperatures.chip_max_c,
            rack=self.params.rack,
            economics=self.params.economics,
            heat_pump_w=float(self.alg.plant.heat_pump_power_w),
            high_grade_heat=self.inputs.dh_mode == "booster",
        )

    def _accumulate(self, dt: float) -> None:
        assert self.alg is not None and self.kpis is not None and self.inputs is not None
        hours = dt / 3600.0
        cooling = self._cooling_power()
        totals = self.totals
        totals.sim_s += dt
        totals.it_kwh += self.alg.it_power_w / 1e3 * hours
        totals.cooling_kwh += cooling.total_w / 1e3 * hours
        totals.pump_kwh += (cooling.tcs_pump_w + cooling.fws_pump_w) / 1e3 * hours
        totals.chiller_kwh += cooling.chiller_w / 1e3 * hours
        totals.fan_kwh += cooling.fan_w / 1e3 * hours
        totals.heat_recovered_kwh += float(self.alg.plant.heat_delivered_w) / 1e3 * hours
        totals.heat_pump_kwh += float(self.alg.plant.heat_pump_power_w) / 1e3 * hours
        totals.water_l += float(self.alg.plant.water_l_per_h) * hours
        totals.cost += self.kpis.net_cost_per_h * hours
        totals.co2_kg += self.kpis.co2_kg_per_h * hours
        if self.alg.tray_throttle.min() < 0.999:
            totals.throttle_s += dt
        totals.lost_compute_kwh += (self.inputs.it_demand_w - self.alg.it_power_w) / 1e3 * hours
        totals.peak_t_chip_c = max(totals.peak_t_chip_c, self.temperatures.chip_max_c)
        totals.min_margin_k = min(totals.min_margin_k, self.kpis.thermal_margin_k)

    def _fdd_signals(self) -> FddSignals:
        assert self.alg is not None and self.kpis is not None
        temps = self.temperatures
        return FddSignals(
            q_hx_w=self.alg.q_hx_w,
            t_return_c=temps.return_c,
            t_hx_hot_out_c=self.alg.t_hx_hot_out_c,
            t_facility_c=temps.facility_c,
            t_hx_cold_out_c=self.alg.t_hx_cold_out_c,
            mass_flow_kg_s=self.alg.mass_flow_kg_s,
            hx_cold_flow_kg_s=self.alg.hx_cold_flow_kg_s,
            flow_m3_s=self.flow_m3_s,
            pump_rise_pa=self.dp_pa,
            pump_speed=self.pump_speed,
            thermal_margin_k=self.kpis.thermal_margin_k,
            throttle=self.alg.throttle,
            chiller_saturated=bool(self.alg.plant.chiller_saturated),
            supply_deviation_k=temps.supply_c - self.setpoints.supply_c,
            wue_l_per_kwh=self.kpis.wue_l_per_kwh,
            hottest_tray=int(np.argmax(temps.chip_c)),
            hotspot_k=temps.chip_max_c - float(np.median(temps.chip_c)),
            junction_rise_max_k=temps.chip_max_c - temps.supply_c,
            junction_rise_mean_k=temps.chip_mean_c - temps.supply_c,
            throttled_trays=int(np.count_nonzero(self.alg.tray_throttle < 0.999)),
        )

    # --- reporting --------------------------------------------------------------------------
    def telemetry(self, include_plan: bool = True) -> dict:
        assert self.alg is not None and self.kpis is not None and self.inputs is not None
        alg, kpis, plant = self.alg, self.kpis, self.alg.plant
        temps = self.temperatures
        cooling = self._cooling_power()
        estimates = self.fdd.estimates()
        tray_flow = alg.tray_flow_lpm
        mean_tray_flow = float(tray_flow.mean())
        # water temperatures between the plant stages, from the same energy balance the plant uses
        facility_capacity_kw_per_k = self.model.facility_flow_kg_s * 4.18
        t_after_dh = alg.t_facility_return_c - float(plant.district_heating_w) / 1e3 / facility_capacity_kw_per_k
        t_after_dry = t_after_dh - float(plant.dry_cooler_w) / 1e3 / facility_capacity_kw_per_k
        data = {
            # hottest accelerator in the rack (what throttles first); the mean is the rack-lumped view
            "t_chip": _rounded(temps.chip_max_c, 2),
            "t_chip_mean": _rounded(temps.chip_mean_c, 2),
            "t_return": _rounded(temps.return_c, 2),
            "t_supply": _rounded(temps.supply_c, 2),
            "t_supply_sp": _rounded(self.setpoints.supply_c, 2),
            "t_facility": _rounded(temps.facility_c, 2),
            "t_facility_return": _rounded(alg.t_facility_return_c, 2),
            "t_plant_sp": _rounded(self.setpoints.plant_supply_c, 2),
            "t_after_dh": _rounded(t_after_dh, 2),
            "t_after_dry": _rounded(t_after_dry, 2),
            "t_plant_out": _rounded(plant.t_outlet_c, 2),
            "flow_lpm": _rounded(self.flow_m3_s * LPM_PER_M3_S, 1),
            "dp_bar": _rounded(self.dp_pa / PA_PER_BAR, 3),
            "pump_speed": _rounded(self.pump_speed, 3),
            "valve": _rounded(self.valve_position, 3),
            "it_kw": _rounded(alg.it_power_w / 1e3, 2),
            "it_demand_kw": _rounded(self.inputs.it_demand_w / 1e3, 2),
            "throttle": _rounded(alg.throttle, 3),
            "q_hx_kw": _rounded(alg.q_hx_w / 1e3, 2),
            "eps_hx": _rounded(alg.hx_effectiveness, 3),
            # heat sold; with the booster that is the heat taken from the facility water plus compressor work
            "dh_kw": _rounded(plant.heat_delivered_w / 1e3, 2),
            "dh_source_kw": _rounded(plant.district_heating_w / 1e3, 2),
            "heat_pump_kw": _rounded(plant.heat_pump_power_w / 1e3, 2),
            "heat_pump_cop": _rounded(plant.heat_pump_cop, 2),
            "dh_mode": self.inputs.dh_mode,
            "dh_demand_kw": _rounded(plant.district_heating_demand_w / 1e3, 1),
            "dry_cooler_kw": _rounded(plant.dry_cooler_w / 1e3, 2),
            "chiller_kw_th": _rounded(plant.chiller_w / 1e3, 2),
            "chiller_cop": _rounded(plant.chiller_cop, 2),
            "chiller_kw": _rounded(cooling.chiller_w / 1e3, 3),
            "fan_kw": _rounded(cooling.fan_w / 1e3, 3),
            "pump_kw": _rounded(cooling.tcs_pump_w / 1e3, 3),
            "fws_pump_kw": _rounded(cooling.fws_pump_w / 1e3, 3),
            "adiabatic": bool(plant.adiabatic_active),
            "chiller_saturated": bool(plant.chiller_saturated),
            "cooling_kw": _rounded(kpis.cooling_power_w / 1e3, 3),
            "ppue": _rounded(kpis.ppue, 4),
            "wue": _rounded(kpis.wue_l_per_kwh, 3),
            "water_l_h": _rounded(plant.water_l_per_h, 1),
            "margin_k": _rounded(kpis.thermal_margin_k, 2),
            "cost_per_h": _rounded(kpis.net_cost_per_h, 4),
            "ere": _rounded(kpis.ere, 4),
            "co2_kg_h": _rounded(kpis.co2_kg_per_h, 3),
            "fouling_est": _rounded(estimates.hx_fouling, 3),
            "pump_health_est": _rounded(estimates.pump_health, 3),
            "hotspot_ratio_est": _rounded(estimates.hotspot_ratio, 3),
            # trays are numbered from the bottom of the rack, starting at 1
            "tray_t_chip": [round(float(v), 2) for v in temps.chip_c],
            "tray_t_out": [round(float(v), 2) for v in alg.tray_outlet_c],
            "tray_flow_lpm": [round(float(v), 2) for v in tray_flow],
            "tray_throttle": [round(float(v), 3) for v in alg.tray_throttle],
            "hottest_tray": int(np.argmax(temps.chip_c)) + 1,
            "hotspot_k": _rounded(temps.chip_max_c - float(np.median(temps.chip_c)), 2),
            "flow_spread_pct": _rounded(100.0 * (tray_flow.max() - tray_flow.min()) / max(mean_tray_flow, 1e-9), 2),
            "supervisor": self.supervisor.describe(),
            "totals": self.totals.to_dict(),
        }
        plan = getattr(self.supervisor, "last_plan", None)
        if include_plan and plan is not None:
            data["plan"] = plan.to_dict()
        return data
