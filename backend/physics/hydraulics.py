"""TCS-loop pressure drop and the VFD centrifugal pump.

Functions are vectorised (floats or NumPy arrays) except the operating-point solver, which is
a scalar root find used once per control step.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import brentq

from physics.params import LPM_PER_M3_S, HydraulicParams, PumpParams
from physics.properties import PG30, FloatOrArray

LAMINAR_LIMIT_RE = 2300.0
TURBULENT_LIMIT_RE = 4000.0


@dataclass(frozen=True)
class PressureDrop:
    cold_plates_pa: FloatOrArray
    manifolds_pa: FloatOrArray
    hx_hot_pa: FloatOrArray
    piping_pa: FloatOrArray

    @property
    def total_pa(self) -> FloatOrArray:
        return self.cold_plates_pa + self.manifolds_pa + self.hx_hot_pa + self.piping_pa


@dataclass(frozen=True)
class PumpPower:
    hydraulic_w: float
    shaft_w: float
    electrical_w: float
    hydraulic_efficiency: float


def friction_factor(reynolds: ArrayLike, relative_roughness: float) -> FloatOrArray:
    """Darcy friction factor: 64/Re (laminar), Swamee-Jain (turbulent), linear blend between."""
    re = np.maximum(np.asarray(reynolds, dtype=float), 1e-9)
    laminar = 64.0 / re
    re_turb = np.maximum(re, TURBULENT_LIMIT_RE)
    turbulent = 0.25 / np.log10(relative_roughness / 3.7 + 5.74 / re_turb**0.9) ** 2
    # the transition blend keeps the system curve continuous, which Brent's method needs
    blend = np.clip((re - LAMINAR_LIMIT_RE) / (TURBULENT_LIMIT_RE - LAMINAR_LIMIT_RE), 0.0, 1.0)
    laminar_at_limit = np.minimum(laminar, 64.0 / LAMINAR_LIMIT_RE)
    transition = (1.0 - blend) * laminar_at_limit + blend * turbulent
    return np.where(re < LAMINAR_LIMIT_RE, laminar, transition)


def tcs_pressure_drop(
    flow_m3_s: ArrayLike,
    t_c: ArrayLike,
    hydraulics: HydraulicParams,
    cold_plate_r_scale: ArrayLike = 1.0,
) -> PressureDrop:
    flow = np.maximum(np.asarray(flow_m3_s, dtype=float), 0.0)
    flow_ratio = flow / (hydraulics.flow_ref_lpm / LPM_PER_M3_S)
    rho = PG30.density(t_c)
    mu = PG30.viscosity(t_c)
    rho_ratio = rho / PG30.density(hydraulics.t_ref_c)
    mu_ratio = mu / PG30.viscosity(hydraulics.t_ref_c)

    design_factor = np.asarray(cold_plate_r_scale, dtype=float) ** (
        -hydraulics.cold_plate_dp_design_exponent
    )
    viscous_share = hydraulics.cold_plate_viscous_fraction
    cold_plates = (
        hydraulics.cold_plates_dp_ref_pa
        * (viscous_share * mu_ratio * flow_ratio + (1.0 - viscous_share) * rho_ratio * flow_ratio**2)
        * design_factor
    )
    manifolds = hydraulics.manifolds_dp_ref_pa * rho_ratio * flow_ratio**2
    hx_hot = hydraulics.hx_hot_dp_ref_pa * rho_ratio**0.8 * mu_ratio**0.2 * flow_ratio**1.8

    diameter = hydraulics.pipe_inner_diameter_m
    velocity = flow / (np.pi * diameter**2 / 4.0)
    reynolds = rho * velocity * diameter / mu
    darcy_f = friction_factor(reynolds, hydraulics.pipe_roughness_m / diameter)
    piping = darcy_f * hydraulics.pipe_equivalent_length_m / diameter * rho * velocity**2 / 2.0

    return PressureDrop(cold_plates, manifolds, hx_hot, piping)


def pump_head(flow_m3_s: ArrayLike, speed: ArrayLike, health: ArrayLike, pump: PumpParams) -> FloatOrArray:
    flow = np.asarray(flow_m3_s, dtype=float)
    return (
        np.asarray(health) ** 2 * np.asarray(speed) ** 2 * pump.shutoff_head_pa
        - pump.curve_coefficient_pa_s2_per_m6 * flow**2
    )


def solve_operating_point(
    speed: float,
    health: float,
    t_c: float,
    hydraulics: HydraulicParams,
    pump: PumpParams,
    cold_plate_r_scale: float = 1.0,
) -> float:
    """Flow where the pump curve meets the system curve, m³/s."""
    if speed <= 0.0 or health <= 0.0:
        return 0.0

    def head_balance(flow: float) -> float:
        system = float(tcs_pressure_drop(flow, t_c, hydraulics, cold_plate_r_scale).total_pa)
        return float(pump_head(flow, speed, health, pump)) - system

    zero_head_flow = health * speed * np.sqrt(pump.shutoff_head_pa / pump.curve_coefficient_pa_s2_per_m6)
    return float(brentq(head_balance, 0.0, zero_head_flow, xtol=1e-9, rtol=1e-10))


def speed_for_flow(
    flow_m3_s: ArrayLike,
    health: ArrayLike,
    t_c: ArrayLike,
    hydraulics: HydraulicParams,
    pump: PumpParams,
    cold_plate_r_scale: ArrayLike = 1.0,
) -> FloatOrArray:
    """Unclipped VFD speed needed for a flow (inverse of the operating point)."""
    flow = np.asarray(flow_m3_s, dtype=float)
    system = tcs_pressure_drop(flow, t_c, hydraulics, cold_plate_r_scale).total_pa
    required_head = system + pump.curve_coefficient_pa_s2_per_m6 * flow**2
    return np.sqrt(required_head / (np.asarray(health) ** 2 * pump.shutoff_head_pa))


def hydraulic_efficiency(
    flow_m3_s: ArrayLike, speed: ArrayLike, health: ArrayLike, pump: PumpParams
) -> FloatOrArray:
    bep_flow = np.maximum(np.asarray(speed, dtype=float), 1e-3) * pump.bep_flow_lpm / LPM_PER_M3_S
    off_design = np.asarray(flow_m3_s, dtype=float) / bep_flow - 1.0
    efficiency = np.asarray(health) * pump.bep_efficiency * (1.0 - off_design**2)
    return np.maximum(efficiency, pump.min_hydraulic_efficiency)


def motor_vfd_efficiency(speed: ArrayLike, pump: PumpParams) -> FloatOrArray:
    # VFD + motor losses grow at low speed (fixed iron/switching losses)
    return pump.motor_vfd_efficiency * (1.0 - 0.15 * (1.0 - np.clip(speed, 0.0, 1.0)) ** 2)


def pump_power(
    flow_m3_s: float, pressure_rise_pa: float, speed: float, health: float, pump: PumpParams
) -> PumpPower:
    hydraulic = max(flow_m3_s, 0.0) * max(pressure_rise_pa, 0.0)
    eta_hyd = float(hydraulic_efficiency(flow_m3_s, speed, health, pump))
    shaft = hydraulic / eta_hyd
    electrical = shaft / float(motor_vfd_efficiency(speed, pump))
    return PumpPower(hydraulic, shaft, electrical, eta_hyd)


def estimate_pump_health(flow_m3_s: float, pressure_rise_pa: float, speed: float, pump: PumpParams) -> float:
    """Invert the pump curve from measured flow, Δp and speed (fault detection residual)."""
    if speed < 0.05:
        return 1.0
    head_at_zero_flow = pressure_rise_pa + pump.curve_coefficient_pa_s2_per_m6 * flow_m3_s**2
    return float(np.sqrt(max(head_at_zero_flow, 0.0) / (speed**2 * pump.shutoff_head_pa)))
