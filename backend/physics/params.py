"""Design parameters of the modelled cooling chain.

Values describe one 150 kW direct-to-chip rack served by a dedicated CDU and a slice of the
facility plant. They are representative engineering numbers, not a specific vendor datasheet.
"""

from dataclasses import dataclass, field

LPM_PER_M3_S = 60_000.0
PA_PER_BAR = 1.0e5


@dataclass(frozen=True)
class RackParams:
    n_packages: int = 72
    # 18 compute trays of 4 accelerators, fed in parallel from the rack manifolds
    n_trays: int = 18
    nameplate_power_w: float = 150e3
    # die + HBM + substrate + lid + copper cold-plate base of one accelerator package
    package_heat_capacity_j_per_k: float = 800.0
    # junction -> cold-plate base (die, TIM, lid), per package
    r_conduction_k_per_w: float = 0.009
    # cold-plate base -> coolant at the reference flow, per package
    r_convection_ref_k_per_w: float = 0.006
    flow_ref_lpm: float = 230.0
    # developing laminar flow in micro-channels: h ~ Re^0.5
    convection_flow_exponent: float = 0.5
    t_throttle_c: float = 85.0
    throttle_band_k: float = 6.0
    throttle_min_fraction: float = 0.5
    return_volume_l: float = 40.0
    supply_volume_l: float = 60.0
    return_metal_heat_capacity_j_per_k: float = 30e3
    supply_metal_heat_capacity_j_per_k: float = 50e3


@dataclass(frozen=True)
class HydraulicParams:
    flow_ref_lpm: float = 230.0
    t_ref_c: float = 38.0
    cold_plates_dp_ref_pa: float = 0.90e5
    cold_plate_viscous_fraction: float = 0.6
    # denser fins lower the convective resistance but raise the pressure drop
    cold_plate_dp_design_exponent: float = 1.5
    manifolds_dp_ref_pa: float = 0.40e5
    hx_hot_dp_ref_pa: float = 0.35e5
    pipe_inner_diameter_m: float = 0.0627
    pipe_equivalent_length_m: float = 45.0
    pipe_roughness_m: float = 4.5e-5


@dataclass(frozen=True)
class ManifoldParams:
    """Vertical supply and return headers of the rack and the tray branches between them."""

    # "U": supply enters and return leaves at the bottom; "Z": return leaves at the top
    layout: str = "U"
    header_inner_diameter_m: float = 0.042
    tray_pitch_m: float = 0.0889  # 2U
    header_roughness_m: float = 1.5e-6  # drawn stainless tube
    # static pressure regain where the supply header slows down after each branch, share of Δ(ρW²/2)
    dividing_regain: float = 0.8
    # branch inflow enters the return header without axial momentum: ideal momentum balance gives 2 Δ(ρW²/2)
    combining_loss: float = 2.0
    # quick disconnects, hoses and tray plumbing in series with the cold plates, at the per-tray reference
    # flow; the headers make up the rest of the lumped `manifolds_dp_ref_pa`
    branch_local_dp_ref_pa: float = 0.36e5


@dataclass(frozen=True)
class PumpParams:
    shutoff_head_pa: float = 4.4e5
    curve_coefficient_pa_s2_per_m6: float = 1.6e9
    bep_flow_lpm: float = 280.0
    bep_efficiency: float = 0.68
    motor_vfd_efficiency: float = 0.92
    min_speed: float = 0.25
    max_speed: float = 1.0
    min_hydraulic_efficiency: float = 0.15


@dataclass(frozen=True)
class CduHxParams:
    ua_ref_w_per_k: float = 38e3
    hot_flow_ref_kg_s: float = 3.9
    cold_flow_ref_kg_s: float = 4.5
    hot_side_share: float = 0.45
    cold_side_share: float = 0.45
    flow_exponent: float = 0.7
    t_hot_ref_c: float = 38.0
    t_cold_ref_c: float = 32.0
    min_valve_position: float = 0.02


@dataclass(frozen=True)
class FacilityParams:
    water_flow_kg_s: float = 4.5
    loop_volume_m3: float = 1.5
    pump_dp_pa: float = 2.0e5
    pump_hydraulic_efficiency: float = 0.70
    pump_motor_efficiency: float = 0.92
    design_approach_k: float = 3.0


@dataclass(frozen=True)
class DistrictHeatingParams:
    # low-temperature (4th/5th generation) network: we heat its return line
    return_temperature_c: float = 30.0
    water_flow_kg_s: float = 3.0
    ua_w_per_k: float = 30e3
    peak_demand_w: float = 150e3
    base_demand_fraction: float = 0.35
    balance_temperature_c: float = 15.0
    design_temperature_c: float = -10.0
    # booster heat pump for a conventional (3rd generation) network, which the recovered heat is too
    # cold to feed directly: the evaporator cools the facility water, the condenser heats the
    # network's supply line
    booster_supply_temperature_c: float = 70.0
    booster_capacity_w: float = 200e3
    booster_second_law_efficiency: float = 0.5
    booster_evaporator_approach_k: float = 3.0
    booster_condenser_approach_k: float = 3.0
    booster_cop_min: float = 1.5
    booster_cop_max: float = 7.0


@dataclass(frozen=True)
class DryCoolerParams:
    max_effectiveness: float = 0.75
    rated_fan_power_w: float = 7.5e3
    rated_air_flow_kg_s: float = 30.0
    pad_effectiveness: float = 0.8
    adiabatic_min_dry_bulb_c: float = 24.0
    bleed_fraction: float = 0.15


@dataclass(frozen=True)
class ChillerParams:
    capacity_w: float = 120e3
    second_law_efficiency: float = 0.45
    evaporator_approach_k: float = 5.0
    condenser_approach_k: float = 12.0
    cop_min: float = 1.8
    cop_max: float = 9.0


@dataclass(frozen=True)
class EconomicParams:
    electricity_price_per_kwh: float = 0.15
    heat_price_per_kwh: float = 0.035
    # 70 °C heat delivered into a city network is worth more than 30-40 °C heat for a low-temperature one
    high_grade_heat_price_per_kwh: float = 0.065
    water_price_per_m3: float = 2.5
    grid_co2_kg_per_kwh: float = 0.35
    displaced_heat_co2_kg_per_kwh: float = 0.20


@dataclass(frozen=True)
class TwinParams:
    rack: RackParams = field(default_factory=RackParams)
    hydraulics: HydraulicParams = field(default_factory=HydraulicParams)
    manifold: ManifoldParams = field(default_factory=ManifoldParams)
    pump: PumpParams = field(default_factory=PumpParams)
    cdu_hx: CduHxParams = field(default_factory=CduHxParams)
    facility: FacilityParams = field(default_factory=FacilityParams)
    district_heating: DistrictHeatingParams = field(default_factory=DistrictHeatingParams)
    dry_cooler: DryCoolerParams = field(default_factory=DryCoolerParams)
    chiller: ChillerParams = field(default_factory=ChillerParams)
    economics: EconomicParams = field(default_factory=EconomicParams)


DEFAULT_PARAMS = TwinParams()
