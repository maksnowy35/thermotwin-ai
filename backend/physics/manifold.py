"""Flow split between the compute trays of one rack.

The trays are parallel branches between a vertical supply header and a vertical return header.
Header pressure changes along the height through wall friction and through the momentum change at
every tee: the supply header slows down after each branch and regains static pressure, the return
header speeds up after each inflow and loses it. Trays at different heights therefore see different
branch pressure differences and take different flows, and a partly blocked cold plate starves its tray.

The lumped `tcs_pressure_drop` stays the system curve the pump works against. This network only
decides how the total flow is shared, so the branch-local losses are calibrated to make the network
reproduce the lumped cold-plate + manifold pressure drop at the reference flow.
"""

import logging
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike

from physics.hydraulics import friction_factor
from physics.params import LPM_PER_M3_S, TwinParams
from physics.properties import PG30

logger = logging.getLogger(__name__)

LAYOUTS = ("U", "Z")
MAX_ITERATIONS = 200
RELAXATION = 0.8
FLOW_TOLERANCE = 1e-11  # relative to the total flow


@dataclass(frozen=True)
class TrayFlowSplit:
    flows_m3_s: np.ndarray
    # static pressure at every tee, relative to the return outlet
    supply_header_pa: np.ndarray
    return_header_pa: np.ndarray
    inlet_to_outlet_pa: float
    iterations: int

    @property
    def fractions(self) -> np.ndarray:
        return self.flows_m3_s / self.flows_m3_s.sum()

    @property
    def branch_dp_pa(self) -> np.ndarray:
        return self.supply_header_pa - self.return_header_pa


def branch_coefficients(
    t_c: float, params: TwinParams, blockage: ArrayLike = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients of the tray branch curve dp = a q + c q² (q = flow through one tray, m³/s).

    `blockage` is the blocked share of cold-plate micro-channels per tray. The open channels carry
    the whole tray flow, so the viscous term grows as 1/(1-b) and the inertial term as 1/(1-b)².
    """
    hydraulics = params.hydraulics
    n_trays = params.rack.n_trays
    q_ref = hydraulics.flow_ref_lpm / LPM_PER_M3_S / n_trays
    rho_ratio = float(PG30.density(t_c) / PG30.density(hydraulics.t_ref_c))
    mu_ratio = float(PG30.viscosity(t_c) / PG30.viscosity(hydraulics.t_ref_c))
    open_share = 1.0 - np.broadcast_to(np.asarray(blockage, dtype=float), (n_trays,))

    viscous_share = hydraulics.cold_plate_viscous_fraction
    a = hydraulics.cold_plates_dp_ref_pa * viscous_share * mu_ratio / q_ref / open_share
    c = (
        hydraulics.cold_plates_dp_ref_pa * (1.0 - viscous_share) / open_share**2
        + params.manifold.branch_local_dp_ref_pa
    ) * rho_ratio / q_ref**2
    return a, c


def branch_flow(dp_pa: ArrayLike, a: ArrayLike, c: ArrayLike) -> np.ndarray:
    """Inverse of dp = a q + c q², written in the form that stays accurate when c q << a."""
    dp = np.maximum(np.asarray(dp_pa, dtype=float), 0.0)
    a = np.asarray(a, dtype=float)
    return 2.0 * dp / (a + np.sqrt(a * a + 4.0 * np.asarray(c) * dp))


def _header_pressures(
    flows: np.ndarray, total: float, rho: float, mu: float, params: TwinParams, layout: str
) -> tuple[np.ndarray, np.ndarray]:
    """Supply-header pressure at each tee relative to the header inlet, and return-header pressure
    at each tee relative to the outlet. Tee 0 is the bottom tray."""
    manifold = params.manifold
    diameter = manifold.header_inner_diameter_m
    area = np.pi * diameter**2 / 4.0
    velocity_head = 0.5 * rho / area**2  # times Q² gives ρW²/2
    length_ratio = manifold.tray_pitch_m / diameter

    def segment_friction(flow: np.ndarray) -> np.ndarray:
        reynolds = rho * np.abs(flow) / area * diameter / mu
        darcy = friction_factor(reynolds, manifold.header_roughness_m / diameter)
        return darcy * length_ratio * velocity_head * flow**2

    cumulative = np.cumsum(flows)
    # supply (dividing) header, fed from below: regain at each tee, friction in the segment above it
    arriving = total - (cumulative - flows)
    leaving = total - cumulative
    regain = manifold.dividing_regain * velocity_head * (arriving**2 - leaving**2)
    friction_above = segment_friction(leaving)
    supply = np.cumsum(regain) - np.concatenate(([0.0], np.cumsum(friction_above)[:-1]))

    if layout == "Z":
        # return flows upward to an outlet above the top tray
        after = cumulative
        merge = manifold.combining_loss * velocity_head * (after**2 - (after - flows) ** 2)
        friction_up = segment_friction(after)[:-1]
        merges_above = np.concatenate((np.cumsum(merge[::-1])[::-1][1:], [0.0]))
        friction_to_outlet = np.concatenate((np.cumsum(friction_up[::-1])[::-1], [0.0]))
        return supply, merges_above + friction_to_outlet

    # U: return flows downward to an outlet below the bottom tray
    after = total - (cumulative - flows)
    merge = manifold.combining_loss * velocity_head * (after**2 - (after - flows) ** 2)
    friction_down = segment_friction(after)[1:]
    merges_below = np.concatenate(([0.0], np.cumsum(merge)[:-1]))
    friction_to_outlet = np.concatenate(([0.0], np.cumsum(friction_down)))
    return supply, merges_below + friction_to_outlet


def _inlet_pressure(total: float, offsets: np.ndarray, a: np.ndarray, c: np.ndarray, guess: float) -> float:
    """Header inlet pressure at which the branches together pass the total flow (Newton).

    The summed branch flow is increasing and concave in the inlet pressure, so Newton approaches
    the root from below after at most one overshoot.
    """
    pressure = guess
    for _ in range(60):
        dp = np.maximum(pressure + offsets, 1e-9)
        root = np.sqrt(a * a + 4.0 * c * dp)
        error = float(np.sum(2.0 * dp / (a + root))) - total
        if abs(error) < 1e-14 * total:
            break
        pressure -= error / float(np.sum(1.0 / root))
    return pressure


def solve_tray_flows(
    total_flow_m3_s: float,
    t_c: float,
    params: TwinParams,
    layout: str | None = None,
    blockage: ArrayLike = 0.0,
) -> TrayFlowSplit:
    layout = layout or params.manifold.layout
    if layout not in LAYOUTS:
        raise ValueError(f"unknown manifold layout {layout!r}; expected one of {LAYOUTS}")
    n_trays = params.rack.n_trays
    total = max(float(total_flow_m3_s), 1e-9)
    rho, mu = float(PG30.density(t_c)), float(PG30.viscosity(t_c))
    a, c = branch_coefficients(t_c, params, blockage)

    flows = np.full(n_trays, total / n_trays)
    mean_flow = total / n_trays
    inlet = float(np.mean(a * mean_flow + c * mean_flow**2))
    iterations = 0
    for iterations in range(1, MAX_ITERATIONS + 1):  # noqa: B007 - the count is reported
        supply, ret = _header_pressures(flows, total, rho, mu, params, layout)
        offsets = supply - ret
        inlet = _inlet_pressure(total, offsets, a, c, inlet)
        target = branch_flow(inlet + offsets, a, c)
        change = float(np.max(np.abs(target - flows)))
        flows = flows + RELAXATION * (target - flows)
        if change < FLOW_TOLERANCE * total:
            break
    else:
        logger.warning("tray flow split did not converge in %d iterations (change %.2e)", MAX_ITERATIONS, change)

    # the relaxed update keeps the sum exact only to round-off; restore it before reporting
    flows *= total / flows.sum()
    supply, ret = _header_pressures(flows, total, rho, mu, params, layout)
    return TrayFlowSplit(
        flows_m3_s=flows,
        supply_header_pa=inlet + supply,
        return_header_pa=ret,
        inlet_to_outlet_pa=inlet,
        iterations=iterations,
    )


@lru_cache(maxsize=4096)
def _cached_fractions(
    params: TwinParams, flow_lpm: int, t_c: int, layout: str, blockage: tuple[float, ...]
) -> np.ndarray:
    split = solve_tray_flows(flow_lpm / LPM_PER_M3_S, float(t_c), params, layout, np.asarray(blockage))
    fractions = split.fractions
    fractions.setflags(write=False)
    return fractions


def tray_flow_fractions(
    params: TwinParams,
    total_flow_lpm: float,
    t_c: float,
    layout: str | None = None,
    blockage: tuple[float, ...] | None = None,
) -> np.ndarray:
    """Share of the rack flow each tray receives (sums to 1), cached on a 1 L/min x 1 K grid.

    Shares move by well under 0.1 % per L/min, far below what the junction temperatures resolve.
    """
    n_trays = params.rack.n_trays
    if n_trays == 1:
        return np.ones(1)
    key = tuple(round(float(b), 3) for b in blockage) if blockage is not None else (0.0,) * n_trays
    return _cached_fractions(
        params, max(round(total_flow_lpm), 1), round(t_c), layout or params.manifold.layout, key
    )
