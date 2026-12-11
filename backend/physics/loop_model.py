"""Transient lumped-capacitance model of rack + CDU + facility loop, integrated with RK45.

Actuator commands (pump flow, valve, plant setpoint) are held constant over one control
interval (zero-order hold), exactly as a PLC would apply them; the plant physics in between is
continuous and integrated by scipy's adaptive Dormand-Prince RK45.

Besides the four temperatures the state carries five energy accumulators. They cost nothing
to integrate and let the tests prove that IT heat + pump work - rejected heat = stored energy.
"""

import logging
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from physics.cold_plate import (
    cold_plate_effectiveness,
    rack_conductance,
    rack_heat_capacity,
    throttle_fraction,
)
from physics.heat_exchanger import cdu_hx_ua, counterflow_duty
from physics.params import LPM_PER_M3_S, TwinParams
from physics.plant import PlantOutput, facility_plant, facility_pump_power
from physics.properties import PG30, WATER

logger = logging.getLogger(__name__)

STATE_NAMES = (
    "t_chip_c",
    "t_return_c",
    "t_supply_c",
    "t_facility_c",
    "e_it_j",
    "e_tcs_pump_j",
    "e_hx_j",
    "e_rejected_j",
    "e_fws_pump_j",
)
N_TEMPERATURES = 4
MIN_MASS_FLOW_KG_S = 1e-6


@dataclass(frozen=True)
class LoopInputs:
    """Inputs held constant over one integration interval."""

    it_demand_w: float
    flow_m3_s: float
    valve_position: float
    plant_setpoint_c: float
    t_dry_bulb_c: float
    t_wet_bulb_c: float
    tcs_pump_shaft_w: float
    hx_fouling: float = 0.0
    cold_plate_r_scale: float = 1.0


@dataclass(frozen=True)
class LoopAlgebraics:
    it_power_w: float
    throttle: float
    mass_flow_kg_s: float
    q_cold_plate_w: float
    cold_plate_effectiveness: float
    q_hx_w: float
    hx_effectiveness: float
    hx_ua_w_per_k: float
    hx_cold_flow_kg_s: float
    t_hx_hot_out_c: float
    t_hx_cold_out_c: float
    t_facility_return_c: float
    plant: PlantOutput


class LoopModel:
    def __init__(self, params: TwinParams, rtol: float = 1e-6):
        self.params = params
        self.rtol = rtol
        rack = params.rack
        rho_ref = float(PG30.density(params.hydraulics.t_ref_c))

        self.chip_capacity_j_per_k = rack_heat_capacity(rack)
        # fluid masses are fixed; thermal expansion is taken by the expansion tank
        self.return_mass_kg = rho_ref * rack.return_volume_l / 1000.0
        self.supply_mass_kg = rho_ref * rack.supply_volume_l / 1000.0
        self.facility_capacity_j_per_k = (
            float(WATER.density(30.0)) * params.facility.loop_volume_m3 * WATER.specific_heat_j_per_kg_k
        )
        self.facility_flow_kg_s = params.facility.water_flow_kg_s
        self.fws_pump_shaft_w, self.fws_pump_electrical_w = facility_pump_power(params.facility)
        # temperatures to 1e-5 K, energy accumulators to 1 J (they reach 1e8-1e9 J)
        self.atol = np.array([1e-5] * N_TEMPERATURES + [1.0] * (len(STATE_NAMES) - N_TEMPERATURES))

    @staticmethod
    def initial_state(t_chip_c: float, t_return_c: float, t_supply_c: float, t_facility_c: float) -> np.ndarray:
        state = np.zeros(len(STATE_NAMES))
        state[:N_TEMPERATURES] = (t_chip_c, t_return_c, t_supply_c, t_facility_c)
        return state

    def algebraics(self, state: np.ndarray, inputs: LoopInputs) -> LoopAlgebraics:
        params = self.params
        t_chip, t_return, t_supply, t_facility = (float(v) for v in state[:N_TEMPERATURES])

        throttle = float(throttle_fraction(t_chip, params.rack))
        it_power = inputs.it_demand_w * throttle

        mass_flow = max(float(PG30.density(t_supply)) * inputs.flow_m3_s, MIN_MASS_FLOW_KG_S)
        flow_lpm = inputs.flow_m3_s * LPM_PER_M3_S
        capacity_in = mass_flow * float(PG30.specific_heat(t_supply))
        conductance = float(rack_conductance(flow_lpm, params.rack, inputs.cold_plate_r_scale))
        eps_cold_plate = float(cold_plate_effectiveness(conductance, capacity_in))
        q_cold_plate = eps_cold_plate * capacity_in * (t_chip - t_supply)

        valve = min(max(inputs.valve_position, params.cdu_hx.min_valve_position), 1.0)
        hx_cold_flow = valve * self.facility_flow_kg_s
        hot_capacity = mass_flow * float(PG30.specific_heat(t_return))
        cold_capacity = hx_cold_flow * WATER.specific_heat_j_per_kg_k
        ua = float(cdu_hx_ua(mass_flow, hx_cold_flow, t_return, t_facility, params.cdu_hx, inputs.hx_fouling))
        q_hx, eps_hx = counterflow_duty(ua, hot_capacity, cold_capacity, t_return, t_facility)
        q_hx = float(q_hx)

        # outlet from the enthalpy balance, not from c_p*ΔT: keeps the bookkeeping exact
        h_hot_out = float(PG30.enthalpy(t_return)) - q_hx / mass_flow
        t_hx_hot_out = float(PG30.temperature_from_enthalpy(h_hot_out))
        t_hx_cold_out = t_facility + q_hx / cold_capacity
        t_facility_return = t_facility + q_hx / (self.facility_flow_kg_s * WATER.specific_heat_j_per_kg_k)

        plant = facility_plant(
            t_facility_return,
            inputs.plant_setpoint_c,
            inputs.t_dry_bulb_c,
            inputs.t_wet_bulb_c,
            self.facility_flow_kg_s,
            params,
        )
        return LoopAlgebraics(
            it_power_w=it_power,
            throttle=throttle,
            mass_flow_kg_s=mass_flow,
            q_cold_plate_w=q_cold_plate,
            cold_plate_effectiveness=eps_cold_plate,
            q_hx_w=q_hx,
            hx_effectiveness=float(eps_hx),
            hx_ua_w_per_k=ua,
            hx_cold_flow_kg_s=hx_cold_flow,
            t_hx_hot_out_c=t_hx_hot_out,
            t_hx_cold_out_c=t_hx_cold_out,
            t_facility_return_c=t_facility_return,
            plant=plant,
        )

    def derivatives(self, _t: float, state: np.ndarray, inputs: LoopInputs) -> np.ndarray:
        alg = self.algebraics(state, inputs)
        _, t_return, t_supply, t_facility = (float(v) for v in state[:N_TEMPERATURES])
        rack = self.params.rack
        m_dot = alg.mass_flow_kg_s
        h_supply = float(PG30.enthalpy(t_supply))

        return_capacity = self.return_mass_kg * float(PG30.specific_heat(t_return)) + (
            rack.return_metal_heat_capacity_j_per_k
        )
        supply_capacity = self.supply_mass_kg * float(PG30.specific_heat(t_supply)) + (
            rack.supply_metal_heat_capacity_j_per_k
        )
        facility_capacity_rate = self.facility_flow_kg_s * WATER.specific_heat_j_per_kg_k
        q_rejected = float(alg.plant.rejected_w)

        derivative = np.empty(len(STATE_NAMES))
        derivative[0] = (alg.it_power_w - alg.q_cold_plate_w) / self.chip_capacity_j_per_k
        derivative[1] = (
            m_dot * (h_supply - float(PG30.enthalpy(t_return))) + alg.q_cold_plate_w
        ) / return_capacity
        derivative[2] = (
            m_dot * (float(PG30.enthalpy(alg.t_hx_hot_out_c)) - h_supply) + inputs.tcs_pump_shaft_w
        ) / supply_capacity
        derivative[3] = (
            facility_capacity_rate * (float(alg.plant.t_outlet_c) - t_facility) + self.fws_pump_shaft_w
        ) / self.facility_capacity_j_per_k
        derivative[4] = alg.it_power_w
        derivative[5] = inputs.tcs_pump_shaft_w
        derivative[6] = alg.q_hx_w
        derivative[7] = q_rejected
        derivative[8] = self.fws_pump_shaft_w
        return derivative

    def integrate(self, state: np.ndarray, dt_s: float, inputs: LoopInputs) -> np.ndarray:
        solution = solve_ivp(
            self.derivatives,
            (0.0, dt_s),
            state,
            method="RK45",
            args=(inputs,),
            rtol=self.rtol,
            atol=self.atol,
            # the loop dynamics are smooth on this scale (fastest time constant ~12 s): starting with a
            # full-interval step usually gets accepted and halves the right-hand-side evaluations
            first_step=min(dt_s, 5.0),
        )
        if not solution.success:
            logger.error("RK45 failed over %.2f s: %s", dt_s, solution.message)
            raise RuntimeError(f"loop integration failed: {solution.message}")
        return solution.y[:, -1]

    def stored_energy_j(self, state: np.ndarray) -> float:
        """Internal energy of all thermal masses relative to 0 °C, consistent with the ODE storage terms."""
        rack = self.params.rack
        t_chip, t_return, t_supply, t_facility = (float(v) for v in state[:N_TEMPERATURES])
        return (
            self.chip_capacity_j_per_k * t_chip
            + self.return_mass_kg * float(PG30.enthalpy(t_return))
            + rack.return_metal_heat_capacity_j_per_k * t_return
            + self.supply_mass_kg * float(PG30.enthalpy(t_supply))
            + rack.supply_metal_heat_capacity_j_per_k * t_supply
            + self.facility_capacity_j_per_k * t_facility
        )
