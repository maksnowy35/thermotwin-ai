"""Cold-plate thermal model, per rack and per compute tray.

Identical packages in parallel collapse exactly into one node with n times the heat capacity,
conductance and flow, so a lumped junction temperature is the per-package one. The rack-level
functions describe all 72 packages at equal flow; `tray_conductance` describes one tray of 4 at
whatever flow share the manifolds give it.
"""

import numpy as np
from numpy.typing import ArrayLike

from physics.params import RackParams
from physics.properties import FloatOrArray


def rack_heat_capacity(rack: RackParams) -> float:
    return rack.n_packages * rack.package_heat_capacity_j_per_k


def package_resistance(
    rack_flow_lpm: ArrayLike,
    rack: RackParams,
    cold_plate_r_scale: ArrayLike = 1.0,
    conduction_scale: ArrayLike = 1.0,
) -> FloatOrArray:
    """Junction-to-coolant resistance of one package, K/W.

    `cold_plate_r_scale` scales only the convective (cold-plate design) part; the die/TIM
    conduction resistance is a property of the package, not of the cold plate. `conduction_scale`
    models a thermal interface that has aged (pump-out, dry-out) since the model was built.
    """
    flow_ratio = np.maximum(np.asarray(rack_flow_lpm, dtype=float), 1e-6) / rack.flow_ref_lpm
    convective = (
        np.asarray(cold_plate_r_scale)
        * rack.r_convection_ref_k_per_w
        * flow_ratio ** (-rack.convection_flow_exponent)
    )
    return np.asarray(conduction_scale) * rack.r_conduction_k_per_w + convective


def rack_conductance(
    rack_flow_lpm: ArrayLike, rack: RackParams, cold_plate_r_scale: ArrayLike = 1.0
) -> FloatOrArray:
    """Junction-to-coolant conductance of the whole rack, W/K."""
    return rack.n_packages / package_resistance(rack_flow_lpm, rack, cold_plate_r_scale)


def tray_conductance(
    tray_flow_lpm: ArrayLike,
    rack: RackParams,
    blockage: ArrayLike = 0.0,
    cold_plate_r_scale: ArrayLike = 1.0,
    conduction_scale: ArrayLike = 1.0,
) -> FloatOrArray:
    """Junction-to-coolant conductance of one tray, W/K.

    `blockage` is the blocked share b of the micro-channels. The open channels keep (1 - b) of the
    wetted area but carry the whole tray flow faster; with h ~ v^n the convective conductance at
    equal tray flow scales as (1 - b)^(1 - n).
    """
    open_share = 1.0 - np.asarray(blockage, dtype=float)
    r_scale = np.asarray(cold_plate_r_scale) / open_share ** (1.0 - rack.convection_flow_exponent)
    # package_resistance works with the rack-level flow ratio; a tray at q sees what a rack at n_trays*q would
    equivalent_rack_flow = np.asarray(tray_flow_lpm, dtype=float) * rack.n_trays
    resistance = package_resistance(equivalent_rack_flow, rack, r_scale, conduction_scale)
    return (rack.n_packages / rack.n_trays) / resistance


def cold_plate_effectiveness(conductance_w_per_k: ArrayLike, capacity_rate_w_per_k: ArrayLike) -> FloatOrArray:
    capacity = np.maximum(np.asarray(capacity_rate_w_per_k, dtype=float), 1e-9)
    return 1.0 - np.exp(-np.asarray(conductance_w_per_k) / capacity)


def throttle_fraction(t_chip_c: ArrayLike, rack: RackParams) -> FloatOrArray:
    """Fraction of demanded IT power the GPUs keep after DVFS throttling."""
    overshoot = np.asarray(t_chip_c, dtype=float) - rack.t_throttle_c
    fraction = 1.0 - (1.0 - rack.throttle_min_fraction) * overshoot / rack.throttle_band_k
    return np.minimum(np.maximum(fraction, rack.throttle_min_fraction), 1.0)


def steady_junction_temperature(
    it_power_w: ArrayLike,
    t_inlet_c: ArrayLike,
    mass_flow_kg_s: ArrayLike,
    specific_heat: ArrayLike,
    rack_flow_lpm: ArrayLike,
    rack: RackParams,
    cold_plate_r_scale: ArrayLike = 1.0,
) -> FloatOrArray:
    """T_chip at steady state without throttling: T_in + Q / (ε m c_p)."""
    capacity = np.asarray(mass_flow_kg_s) * np.asarray(specific_heat)
    effectiveness = cold_plate_effectiveness(rack_conductance(rack_flow_lpm, rack, cold_plate_r_scale), capacity)
    return np.asarray(t_inlet_c) + np.asarray(it_power_w) / (effectiveness * capacity)
