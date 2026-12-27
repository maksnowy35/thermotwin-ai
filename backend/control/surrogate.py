"""Reduced-order, vectorised physics surrogate used by the MPC.

Same component models as the RK45 plant (cold-plate ε-NTU, CDU ε-NTU, plant dispatch, pump curve)
but with fluid properties frozen at the current operating point and an exponential-Euler update
of each thermal node. That lets ~100 candidate setpoint trajectories x 48 horizon steps evaluate
in a few milliseconds, which is what makes a 10 s MPC period affordable on a 0.1-CPU host.
"""

from dataclasses import dataclass

import numpy as np

from physics.cold_plate import rack_conductance, rack_heat_capacity, throttle_fraction
from physics.heat_exchanger import cdu_hx_ua, counterflow_duty
from physics.hydraulics import hydraulic_efficiency, motor_vfd_efficiency, speed_for_flow, tcs_pressure_drop
from physics.params import LPM_PER_M3_S, TwinParams
from physics.plant import facility_plant, facility_pump_power
from physics.properties import PG30, WATER


@dataclass(frozen=True)
class SurrogateInputs:
    t_chip_c: float
    t_return_c: float
    t_supply_c: float
    t_facility_c: float
    supply_setpoint_now_c: float
    flow_setpoint_now_lpm: float
    plant_offset_k: float
    # planned IT load: one profile (n_steps,) shared by all candidates, or one per candidate (n, n_steps)
    load_w: np.ndarray
    t_dry_bulb_c: float
    t_wet_bulb_c: float
    pump_health: float = 1.0
    hx_fouling: float = 0.0
    dh_mode: str = "direct"


def ramped_setpoints(
    now: float, targets: np.ndarray, ramp_per_s: float, step_s: float, n_steps: int
) -> np.ndarray:
    """Setpoint trajectories that chase their targets at the actuator ramp limit.

    `targets` is one target per candidate (n,) or a target per candidate and step (n, n_steps).
    """
    targets = np.asarray(targets, dtype=float)
    if targets.ndim == 1:
        reach = ramp_per_s * step_s * np.arange(1, n_steps + 1)
        return now + np.clip(targets[:, None] - now, -reach, reach)
    trajectory = np.empty_like(targets)
    value = np.full(targets.shape[0], float(now))
    max_move = ramp_per_s * step_s
    for k in range(n_steps):
        value = value + np.clip(targets[:, k] - value, -max_move, max_move)
        trajectory[:, k] = value
    return trajectory


@dataclass(frozen=True)
class SurrogateResult:
    supply_setpoint_c: np.ndarray
    flow_lpm: np.ndarray
    t_chip_c: np.ndarray
    t_return_c: np.ndarray
    t_supply_c: np.ndarray
    cooling_w: np.ndarray
    cost_per_h: np.ndarray
    heat_recovered_w: np.ndarray
    water_l_per_h: np.ndarray


class CoolingSurrogate:
    def __init__(self, params: TwinParams, step_s: float):
        self.params = params
        self.step_s = step_s
        rack = params.rack
        rho_ref = float(PG30.density(params.hydraulics.t_ref_c))
        self.chip_capacity = rack_heat_capacity(rack)
        self.return_mass = rho_ref * rack.return_volume_l / 1000.0
        self.supply_mass = rho_ref * rack.supply_volume_l / 1000.0
        self.facility_flow = params.facility.water_flow_kg_s
        self.facility_capacity_rate = self.facility_flow * WATER.specific_heat_j_per_kg_k
        self.facility_capacity = float(WATER.density(30.0)) * params.facility.loop_volume_m3 * (
            WATER.specific_heat_j_per_kg_k
        )
        self.fws_shaft_w, self.fws_electrical_w = facility_pump_power(params.facility)

    def simulate(
        self,
        inputs: SurrogateInputs,
        supply_targets_c: np.ndarray,
        flow_targets_lpm: np.ndarray,
        supply_ramp_k_per_s: float,
        flow_ramp_lpm_per_s: float,
        max_flow_lpm: float,
    ) -> SurrogateResult:
        params = self.params
        n_steps = np.shape(inputs.load_w)[-1]
        n_candidates = len(supply_targets_c)
        load = np.broadcast_to(np.asarray(inputs.load_w, dtype=float), (n_candidates, n_steps))

        supply_sp = ramped_setpoints(
            inputs.supply_setpoint_now_c, supply_targets_c, supply_ramp_k_per_s, self.step_s, n_steps
        )
        flow_sp = ramped_setpoints(
            inputs.flow_setpoint_now_lpm, flow_targets_lpm, flow_ramp_lpm_per_s, self.step_s, n_steps
        )
        flow_lpm = np.minimum(flow_sp, max_flow_lpm)

        # properties frozen at the current operating point
        t_mean = 0.5 * (inputs.t_return_c + inputs.t_supply_c)
        cp_supply = float(PG30.specific_heat(inputs.t_supply_c))
        cp_return = float(PG30.specific_heat(inputs.t_return_c))
        mass_flow = float(PG30.density(inputs.t_supply_c)) * flow_lpm / LPM_PER_M3_S
        capacity = mass_flow * cp_supply
        eps_cold_plate = 1.0 - np.exp(-rack_conductance(flow_lpm, params.rack) / capacity)
        hx_ua = np.asarray(cdu_hx_ua(
            mass_flow, self.facility_flow, inputs.t_return_c, inputs.t_facility_c, params.cdu_hx, inputs.hx_fouling
        ))

        flow_m3_s = flow_lpm / LPM_PER_M3_S
        dp = tcs_pressure_drop(flow_m3_s, t_mean, params.hydraulics).total_pa
        speed = np.clip(
            speed_for_flow(flow_m3_s, inputs.pump_health, t_mean, params.hydraulics, params.pump),
            params.pump.min_speed,
            params.pump.max_speed,
        )
        pump_shaft = flow_m3_s * dp / hydraulic_efficiency(flow_m3_s, speed, inputs.pump_health, params.pump)
        pump_electrical = pump_shaft / motor_vfd_efficiency(speed, params.pump)

        supply_capacity = self.supply_mass * cp_supply + params.rack.supply_metal_heat_capacity_j_per_k
        return_capacity = self.return_mass * cp_return + params.rack.return_metal_heat_capacity_j_per_k

        t_chip = np.full(n_candidates, inputs.t_chip_c)
        t_return = np.full(n_candidates, inputs.t_return_c)
        t_supply = np.full(n_candidates, inputs.t_supply_c)
        t_facility = np.full(n_candidates, inputs.t_facility_c)
        shape = (n_candidates, n_steps)
        out_chip, out_return, out_supply = np.empty(shape), np.empty(shape), np.empty(shape)
        out_cooling, out_dh, out_water = np.empty(shape), np.empty(shape), np.empty(shape)
        out_heat_pump = np.empty(shape)

        step = self.step_s
        for k in range(n_steps):
            cap_k = capacity[:, k]
            eps_k = eps_cold_plate[:, k]
            shaft_k = pump_shaft[:, k]

            # the valve loop holds the setpoint as long as the CDU can reject enough heat
            q_max, _ = counterflow_duty(
                hx_ua[:, k], mass_flow[:, k] * cp_return, self.facility_capacity_rate, t_return, t_facility
            )
            q_needed = mass_flow[:, k] * cp_return * (t_return - supply_sp[:, k]) + shaft_k
            q_hx = np.clip(q_needed, 0.0, np.maximum(q_max, 0.0))
            supply_eq = t_return - (q_hx - shaft_k) / (mass_flow[:, k] * cp_return)
            t_supply = supply_eq + (t_supply - supply_eq) * np.exp(-step * cap_k / supply_capacity)

            q_it = load[:, k] * throttle_fraction(t_chip, params.rack)
            chip_eq = t_supply + q_it / (eps_k * cap_k)
            t_chip = chip_eq + (t_chip - chip_eq) * np.exp(-step * eps_k * cap_k / self.chip_capacity)
            return_eq = t_supply + eps_k * (t_chip - t_supply)
            t_return = return_eq + (t_return - return_eq) * np.exp(-step * cap_k / return_capacity)

            plant = facility_plant(
                t_facility + q_hx / self.facility_capacity_rate,
                supply_sp[:, k] - inputs.plant_offset_k,
                inputs.t_dry_bulb_c,
                inputs.t_wet_bulb_c,
                self.facility_flow,
                params,
                inputs.dh_mode,
            )
            facility_eq = plant.t_outlet_c + self.fws_shaft_w / self.facility_capacity_rate
            t_facility = facility_eq + (t_facility - facility_eq) * np.exp(
                -step * self.facility_capacity_rate / self.facility_capacity
            )

            out_chip[:, k] = t_chip
            out_return[:, k] = t_return
            out_supply[:, k] = t_supply
            out_cooling[:, k] = (
                pump_electrical[:, k] + self.fws_electrical_w + plant.fan_power_w + plant.chiller_power_w
            )
            out_dh[:, k] = plant.heat_delivered_w
            out_heat_pump[:, k] = plant.heat_pump_power_w
            out_water[:, k] = plant.water_l_per_h

        economics = params.economics
        heat_price = (
            economics.high_grade_heat_price_per_kwh if inputs.dh_mode == "booster" else economics.heat_price_per_kwh
        )
        cost_per_h = (
            (out_cooling + out_heat_pump) / 1000.0 * economics.electricity_price_per_kwh
            + out_water / 1000.0 * economics.water_price_per_m3
            - out_dh / 1000.0 * heat_price
        )
        return SurrogateResult(
            supply_setpoint_c=supply_sp,
            flow_lpm=flow_lpm,
            t_chip_c=out_chip,
            t_return_c=out_return,
            t_supply_c=out_supply,
            cooling_w=out_cooling,
            cost_per_h=cost_per_h,
            heat_recovered_w=out_dh,
            water_l_per_h=out_water,
        )
