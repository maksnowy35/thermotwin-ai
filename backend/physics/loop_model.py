"""Transient lumped-capacitance model of rack + CDU + facility loop, integrated with RK45.

Actuator commands (pump flow, valve, plant setpoint) are held constant over one control
interval (zero-order hold), exactly as a PLC would apply them; the plant physics in between is
continuous and integrated by scipy's adaptive Dormand-Prince RK45.

The rack is resolved per compute tray: every tray has its own junction node, its share of the rack
flow (from the manifold network), its own cold-plate condition and its own DVFS throttling, and all
tray outlets mix in the return header. With one tray, or with equal shares and clean cold plates,
the equations reduce exactly to the rack-lumped model.

Besides the temperatures the state carries five energy accumulators. They cost nothing to
integrate and let the tests prove that IT heat + pump work - rejected heat = stored energy.

State layout for n trays: [tray junctions (n), return, supply, facility, energies (5)].
"""

import logging
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from physics.cold_plate import (
    cold_plate_effectiveness,
    rack_heat_capacity,
    throttle_fraction,
    tray_conductance,
)
from physics.heat_exchanger import cdu_hx_ua, counterflow_duty
from physics.params import LPM_PER_M3_S, TwinParams
from physics.plant import PlantOutput, facility_plant, facility_pump_power
from physics.properties import PG30, WATER

logger = logging.getLogger(__name__)

FLUID_NODES = ("t_return_c", "t_supply_c", "t_facility_c")
ENERGY_NAMES = ("e_it_j", "e_tcs_pump_j", "e_hx_j", "e_rejected_j", "e_fws_pump_j")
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
    # share of the rack flow each tray receives (manifold network); None means equal shares
    tray_flow_fractions: np.ndarray | None = None
    # blocked share of the cold-plate micro-channels per tray; None means clean plates
    tray_blockage: np.ndarray | None = None
    # die-to-cold-plate (TIM) resistance relative to the design value, on every package
    conduction_scale: float = 1.0
    # district heating: "direct" exchanger into a low-temperature network or "booster" heat pump
    dh_mode: str = "direct"


@dataclass(frozen=True)
class LoopTemperatures:
    chip_c: np.ndarray
    return_c: float
    supply_c: float
    facility_c: float

    @property
    def chip_max_c(self) -> float:
        return float(self.chip_c.max())

    @property
    def chip_mean_c(self) -> float:
        return float(self.chip_c.mean())


@dataclass(frozen=True)
class LoopAlgebraics:
    it_power_w: float
    # share of the demanded IT power the rack keeps after per-tray DVFS throttling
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
    tray_it_power_w: np.ndarray
    tray_throttle: np.ndarray
    tray_q_w: np.ndarray
    tray_flow_lpm: np.ndarray
    # coolant leaving each tray, before the return header mixes them
    tray_outlet_c: np.ndarray


class LoopModel:
    def __init__(self, params: TwinParams, rtol: float = 1e-6):
        self.params = params
        self.rtol = rtol
        rack = params.rack
        rho_ref = float(PG30.density(params.hydraulics.t_ref_c))

        self.n_trays = rack.n_trays
        self.i_return = self.n_trays
        self.i_supply = self.n_trays + 1
        self.i_facility = self.n_trays + 2
        self.i_energy = self.n_trays + len(FLUID_NODES)
        self.n_states = self.i_energy + len(ENERGY_NAMES)

        self.chip_capacity_j_per_k = rack_heat_capacity(rack)
        self.tray_capacity_j_per_k = self.chip_capacity_j_per_k / self.n_trays
        self.equal_shares = np.full(self.n_trays, 1.0 / self.n_trays)
        self.clean_plates = np.zeros(self.n_trays)
        # fluid masses are fixed; thermal expansion is taken by the expansion tank
        self.return_mass_kg = rho_ref * rack.return_volume_l / 1000.0
        self.supply_mass_kg = rho_ref * rack.supply_volume_l / 1000.0
        self.facility_capacity_j_per_k = (
            float(WATER.density(30.0)) * params.facility.loop_volume_m3 * WATER.specific_heat_j_per_kg_k
        )
        self.facility_flow_kg_s = params.facility.water_flow_kg_s
        self.fws_pump_shaft_w, self.fws_pump_electrical_w = facility_pump_power(params.facility)
        # temperatures to 1e-5 K, energy accumulators to 1 J (they reach 1e8-1e9 J)
        self.atol = np.array([1e-5] * self.i_energy + [1.0] * len(ENERGY_NAMES))

    # --- state helpers ------------------------------------------------------------------------
    def state_names(self) -> tuple[str, ...]:
        trays = ("t_chip_c",) if self.n_trays == 1 else tuple(f"t_chip_tray{i + 1}_c" for i in range(self.n_trays))
        return trays + FLUID_NODES + ENERGY_NAMES

    def initial_state(
        self, t_chip_c: float | np.ndarray, t_return_c: float, t_supply_c: float, t_facility_c: float
    ) -> np.ndarray:
        state = np.zeros(self.n_states)
        state[: self.n_trays] = t_chip_c
        state[self.i_return : self.i_energy] = (t_return_c, t_supply_c, t_facility_c)
        return state

    def temperatures(self, state: np.ndarray) -> LoopTemperatures:
        return LoopTemperatures(
            chip_c=state[: self.n_trays],
            return_c=float(state[self.i_return]),
            supply_c=float(state[self.i_supply]),
            facility_c=float(state[self.i_facility]),
        )

    def energies(self, state: np.ndarray) -> np.ndarray:
        """IT heat, TCS pump work, CDU duty, rejected heat, facility pump work (J since the start)."""
        return state[self.i_energy :]

    # --- physics --------------------------------------------------------------------------------
    def algebraics(self, state: np.ndarray, inputs: LoopInputs) -> LoopAlgebraics:
        params = self.params
        chip = state[: self.n_trays]
        t_return, t_supply, t_facility = (float(v) for v in state[self.i_return : self.i_energy])
        shares = self.equal_shares if inputs.tray_flow_fractions is None else inputs.tray_flow_fractions
        blockage = self.clean_plates if inputs.tray_blockage is None else inputs.tray_blockage

        tray_throttle = np.asarray(throttle_fraction(chip, params.rack))
        tray_power = inputs.it_demand_w / self.n_trays * tray_throttle
        it_power = float(tray_power.sum())

        mass_flow = max(float(PG30.density(t_supply)) * inputs.flow_m3_s, MIN_MASS_FLOW_KG_S)
        cp_supply = float(PG30.specific_heat(t_supply))
        tray_mass_flow = mass_flow * shares
        tray_capacity_rate = tray_mass_flow * cp_supply
        tray_flow_lpm = inputs.flow_m3_s * LPM_PER_M3_S * shares
        conductance = tray_conductance(
            tray_flow_lpm, params.rack, blockage, inputs.cold_plate_r_scale, inputs.conduction_scale
        )
        tray_eps = np.asarray(cold_plate_effectiveness(conductance, tray_capacity_rate))
        tray_q = tray_eps * tray_capacity_rate * (chip - t_supply)
        q_cold_plate = float(tray_q.sum())
        h_supply = float(PG30.enthalpy(t_supply))
        tray_outlet = PG30.temperature_from_enthalpy(h_supply + tray_q / np.maximum(tray_mass_flow, 1e-12))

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
            inputs.dh_mode,
        )
        demand = max(inputs.it_demand_w, 1e-9)
        return LoopAlgebraics(
            it_power_w=it_power,
            throttle=min(it_power / demand, 1.0),
            mass_flow_kg_s=mass_flow,
            q_cold_plate_w=q_cold_plate,
            # flow-weighted, so it equals the lumped rack effectiveness when the shares are equal
            cold_plate_effectiveness=float(np.dot(tray_eps, shares)),
            q_hx_w=q_hx,
            hx_effectiveness=float(eps_hx),
            hx_ua_w_per_k=ua,
            hx_cold_flow_kg_s=hx_cold_flow,
            t_hx_hot_out_c=t_hx_hot_out,
            t_hx_cold_out_c=t_hx_cold_out,
            t_facility_return_c=t_facility_return,
            plant=plant,
            tray_it_power_w=tray_power,
            tray_throttle=tray_throttle,
            tray_q_w=tray_q,
            tray_flow_lpm=tray_flow_lpm,
            tray_outlet_c=np.asarray(tray_outlet),
        )

    def derivatives(self, _t: float, state: np.ndarray, inputs: LoopInputs) -> np.ndarray:
        alg = self.algebraics(state, inputs)
        t_return, t_supply, t_facility = (float(v) for v in state[self.i_return : self.i_energy])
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

        derivative = np.empty(self.n_states)
        derivative[: self.n_trays] = (alg.tray_it_power_w - alg.tray_q_w) / self.tray_capacity_j_per_k
        # the return header receives every tray's heat: mixing the outlets is exactly this sum
        derivative[self.i_return] = (
            m_dot * (h_supply - float(PG30.enthalpy(t_return))) + alg.q_cold_plate_w
        ) / return_capacity
        derivative[self.i_supply] = (
            m_dot * (float(PG30.enthalpy(alg.t_hx_hot_out_c)) - h_supply) + inputs.tcs_pump_shaft_w
        ) / supply_capacity
        derivative[self.i_facility] = (
            facility_capacity_rate * (float(alg.plant.t_outlet_c) - t_facility) + self.fws_pump_shaft_w
        ) / self.facility_capacity_j_per_k
        derivative[self.i_energy :] = (
            alg.it_power_w,
            inputs.tcs_pump_shaft_w,
            alg.q_hx_w,
            float(alg.plant.rejected_w),
            self.fws_pump_shaft_w,
        )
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
        temps = self.temperatures(state)
        return (
            self.tray_capacity_j_per_k * float(temps.chip_c.sum())
            + self.return_mass_kg * float(PG30.enthalpy(temps.return_c))
            + rack.return_metal_heat_capacity_j_per_k * temps.return_c
            + self.supply_mass_kg * float(PG30.enthalpy(temps.supply_c))
            + rack.supply_metal_heat_capacity_j_per_k * temps.supply_c
            + self.facility_capacity_j_per_k * temps.facility_c
        )
