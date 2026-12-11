"""Facility heat-rejection plant: district-heating recovery, adiabatic dry cooler, trim chiller.

The plant regulates its outlet (facility supply) to a setpoint. Sinks are dispatched in order of
value: sold heat first, then free cooling, then compressor cooling for whatever is left.
Vectorised so the MPC surrogate and the Pareto sweep can evaluate many operating points at once.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from physics.heat_exchanger import counterflow_duty
from physics.params import DistrictHeatingParams, FacilityParams, TwinParams
from physics.properties import (
    AIR_SPECIFIC_HEAT_J_PER_KG_K,
    WATER,
    WATER_LATENT_HEAT_J_PER_KG,
    FloatOrArray,
)

KELVIN_OFFSET = 273.15


@dataclass(frozen=True)
class PlantOutput:
    t_outlet_c: FloatOrArray
    district_heating_w: FloatOrArray
    dry_cooler_w: FloatOrArray
    chiller_w: FloatOrArray
    chiller_cop: FloatOrArray
    chiller_power_w: FloatOrArray
    fan_power_w: FloatOrArray
    water_l_per_h: FloatOrArray
    adiabatic_active: FloatOrArray
    chiller_saturated: FloatOrArray
    district_heating_demand_w: FloatOrArray

    @property
    def rejected_w(self) -> FloatOrArray:
        return self.district_heating_w + self.dry_cooler_w + self.chiller_w


def district_heating_demand(t_dry_bulb_c: ArrayLike, dh: DistrictHeatingParams) -> FloatOrArray:
    """Heat the DH network can absorb: degree-day space heating on top of a hot-water base load."""
    heating_share = (dh.balance_temperature_c - np.asarray(t_dry_bulb_c, dtype=float)) / (
        dh.balance_temperature_c - dh.design_temperature_c
    )
    return dh.peak_demand_w * np.minimum(np.maximum(heating_share, dh.base_demand_fraction), 1.0)


def facility_pump_power(facility: FacilityParams) -> tuple[float, float]:
    """Shaft and electrical power of the fixed-speed facility-water pump, W."""
    volume_flow = facility.water_flow_kg_s / float(WATER.density(30.0))
    shaft = volume_flow * facility.pump_dp_pa / facility.pump_hydraulic_efficiency
    return shaft, shaft / facility.pump_motor_efficiency


def facility_plant(
    t_return_c: ArrayLike,
    setpoint_c: ArrayLike,
    t_dry_bulb_c: ArrayLike,
    t_wet_bulb_c: ArrayLike,
    water_flow_kg_s: float,
    params: TwinParams,
) -> PlantOutput:
    dh, cooler, chiller = params.district_heating, params.dry_cooler, params.chiller
    cw = water_flow_kg_s * WATER.specific_heat_j_per_kg_k
    t_return = np.asarray(t_return_c, dtype=float)
    setpoint = np.asarray(setpoint_c, dtype=float)
    t_db = np.asarray(t_dry_bulb_c, dtype=float)
    t_wb = np.asarray(t_wet_bulb_c, dtype=float)

    # 1) district heating: never cool below the setpoint, never exceed what the network takes
    needed_total = np.maximum(cw * (t_return - setpoint), 0.0)
    demand = district_heating_demand(t_db, dh)
    dh_available, _ = counterflow_duty(
        dh.ua_w_per_k, cw, dh.water_flow_kg_s * WATER.specific_heat_j_per_kg_k, t_return, dh.return_temperature_c
    )
    q_dh = np.maximum(np.minimum(np.minimum(dh_available, demand), needed_total), 0.0)
    t_after_dh = t_return - q_dh / cw

    # 2) dry cooler; spray pads only when dry mode is short of duty on a warm day
    needed_after_dh = np.maximum(cw * (t_after_dh - setpoint), 0.0)
    dry_capacity = cooler.max_effectiveness * cw * np.maximum(t_after_dh - t_db, 0.0)
    adiabatic = (dry_capacity < needed_after_dh) & (t_db >= cooler.adiabatic_min_dry_bulb_c)
    t_air_in = np.where(adiabatic, t_db - cooler.pad_effectiveness * (t_db - t_wb), t_db)
    capacity = cooler.max_effectiveness * cw * np.maximum(t_after_dh - t_air_in, 0.0)
    q_dry = np.minimum(needed_after_dh, capacity)
    fan_fraction = np.where(capacity > 1.0, q_dry / np.maximum(capacity, 1.0), 0.0)
    fan_power = cooler.rated_fan_power_w * fan_fraction**3
    evaporation_kg_s = np.where(
        adiabatic,
        fan_fraction * cooler.rated_air_flow_kg_s * AIR_SPECIFIC_HEAT_J_PER_KG_K * (t_db - t_air_in)
        / WATER_LATENT_HEAT_J_PER_KG,
        0.0,
    )
    water_l_per_h = evaporation_kg_s * (1.0 + cooler.bleed_fraction) * 3600.0
    t_after_dry = t_after_dh - q_dry / cw

    # 3) trim chiller takes the remainder up to its capacity
    needed_after_dry = np.maximum(cw * (t_after_dry - setpoint), 0.0)
    q_chiller = np.minimum(needed_after_dry, chiller.capacity_w)
    t_outlet = t_after_dry - q_chiller / cw
    t_evap_k = t_outlet - chiller.evaporator_approach_k + KELVIN_OFFSET
    t_cond_k = t_db + chiller.condenser_approach_k + KELVIN_OFFSET
    lift_k = np.maximum(t_cond_k - t_evap_k, 1.0)
    cop = np.minimum(np.maximum(chiller.second_law_efficiency * t_evap_k / lift_k, chiller.cop_min), chiller.cop_max)
    chiller_power = q_chiller / cop

    return PlantOutput(
        t_outlet_c=t_outlet,
        district_heating_w=q_dh,
        dry_cooler_w=q_dry,
        chiller_w=q_chiller,
        chiller_cop=cop,
        chiller_power_w=chiller_power,
        fan_power_w=fan_power,
        water_l_per_h=water_l_per_h,
        adiabatic_active=adiabatic,
        chiller_saturated=needed_after_dry > chiller.capacity_w + 1.0,
        district_heating_demand_w=demand,
    )
