"""Rack manifold network: mass conservation, the two header regimes, calibration, blocked plates."""

from dataclasses import replace

import numpy as np
import pytest

from physics.hydraulics import tcs_pressure_drop
from physics.manifold import branch_coefficients, solve_tray_flows, tray_flow_fractions
from physics.params import DEFAULT_PARAMS, LPM_PER_M3_S, TwinParams

N_TRAYS = DEFAULT_PARAMS.rack.n_trays
REFERENCE_FLOW = 230.0 / LPM_PER_M3_S


def with_manifold(**changes: float) -> TwinParams:
    return replace(DEFAULT_PARAMS, manifold=replace(DEFAULT_PARAMS.manifold, **changes))


def spread(fractions: np.ndarray) -> float:
    """(max - min) / mean of the tray flows."""
    return float((fractions.max() - fractions.min()) * len(fractions))


def blocked(tray: int, share: float) -> np.ndarray:
    blockage = np.zeros(N_TRAYS)
    blockage[tray] = share
    return blockage


@pytest.mark.parametrize("layout", ["U", "Z"])
@pytest.mark.parametrize("flow_lpm", [120.0, 230.0, 330.0])
@pytest.mark.parametrize("blockage", [0.0, 0.5])
def test_branch_flows_add_up_to_the_rack_flow(layout, flow_lpm, blockage):
    split = solve_tray_flows(flow_lpm / LPM_PER_M3_S, 38.0, DEFAULT_PARAMS, layout, blocked(4, blockage))
    assert split.flows_m3_s.sum() == pytest.approx(flow_lpm / LPM_PER_M3_S, rel=1e-12)
    assert np.all(split.flows_m3_s > 0.0)
    # every branch sits on its own curve at the solved header pressures
    a, c = branch_coefficients(38.0, DEFAULT_PARAMS, blocked(4, blockage))
    q = split.flows_m3_s
    assert np.allclose(a * q + c * q * q, split.branch_dp_pa, rtol=1e-8)


def test_ideal_headers_split_the_flow_evenly():
    wide = with_manifold(header_inner_diameter_m=1.0)  # header velocity ~5 mm/s: no header effects left
    for layout in ("U", "Z"):
        fractions = solve_tray_flows(REFERENCE_FLOW, 38.0, wide, layout).fractions
        assert np.allclose(fractions, 1.0 / N_TRAYS, atol=1e-7)


def test_friction_dominated_headers_favour_reverse_return():
    """With friction only, Z-type gives every tray the same path length (reverse return)."""
    friction_only = with_manifold(dividing_regain=0.0, combining_loss=0.0, header_inner_diameter_m=0.025)
    u_spread = spread(solve_tray_flows(REFERENCE_FLOW, 38.0, friction_only, "U").fractions)
    z_spread = spread(solve_tray_flows(REFERENCE_FLOW, 38.0, friction_only, "Z").fractions)
    assert z_spread < 0.5 * u_spread


def test_momentum_dominated_headers_favour_u_type():
    """With momentum only, static regain in the supply header partly cancels the return-header drop in U."""
    momentum_only = with_manifold(tray_pitch_m=1e-6)  # friction length ~0, tee momentum unchanged
    u_spread = spread(solve_tray_flows(REFERENCE_FLOW, 38.0, momentum_only, "U").fractions)
    z_spread = spread(solve_tray_flows(REFERENCE_FLOW, 38.0, momentum_only, "Z").fractions)
    assert u_spread < z_spread


def test_default_rack_starves_the_far_end_of_the_return_path():
    u_shares = solve_tray_flows(REFERENCE_FLOW, 38.0, DEFAULT_PARAMS, "U").fractions
    z_shares = solve_tray_flows(REFERENCE_FLOW, 38.0, DEFAULT_PARAMS, "Z").fractions
    # U: the return drains at the bottom, so the top trays see the smallest pressure difference
    assert np.all(np.diff(u_shares) < 0.0)
    # Z: the return drains at the top, so the bottom trays do
    assert np.all(np.diff(z_shares) > 0.0)
    # a well-sized rack manifold keeps the spread to a few percent
    assert 0.01 < spread(u_shares) < 0.06


@pytest.mark.parametrize("flow_lpm", [150.0, 230.0, 330.0])
def test_network_reproduces_the_lumped_rack_pressure_drop(flow_lpm):
    flow = flow_lpm / LPM_PER_M3_S
    lumped = tcs_pressure_drop(flow, 38.0, DEFAULT_PARAMS.hydraulics)
    network = solve_tray_flows(flow, 38.0, DEFAULT_PARAMS, "U").inlet_to_outlet_pa
    assert network == pytest.approx(float(lumped.cold_plates_pa + lumped.manifolds_pa), rel=0.01)


def test_blocked_cold_plate_starves_its_tray():
    clean = solve_tray_flows(REFERENCE_FLOW, 38.0, DEFAULT_PARAMS, "U").flows_m3_s
    clogged = solve_tray_flows(REFERENCE_FLOW, 38.0, DEFAULT_PARAMS, "U", blocked(11, 0.5)).flows_m3_s
    assert int(np.argmin(clogged)) == 11
    assert clogged[11] < 0.7 * clean[11]
    others = np.arange(N_TRAYS) != 11
    assert np.all(clogged[others] > clean[others])


def test_shares_barely_move_with_flow_so_a_coarse_cache_is_exact_enough():
    low = solve_tray_flows(150.0 / LPM_PER_M3_S, 38.0, DEFAULT_PARAMS, "U").fractions
    high = solve_tray_flows(330.0 / LPM_PER_M3_S, 38.0, DEFAULT_PARAMS, "U").fractions
    assert np.max(np.abs(low - high)) * N_TRAYS < 0.01


def test_cached_shares_match_the_solver():
    cached = tray_flow_fractions(DEFAULT_PARAMS, 230.2, 38.3, "Z")
    solved = solve_tray_flows(REFERENCE_FLOW, 38.0, DEFAULT_PARAMS, "Z").fractions
    assert np.allclose(cached, solved, rtol=1e-12)
    assert not cached.flags.writeable


def test_single_tray_rack_takes_all_the_flow():
    single = replace(DEFAULT_PARAMS, rack=replace(DEFAULT_PARAMS.rack, n_trays=1))
    assert tray_flow_fractions(single, 230.0, 38.0).tolist() == [1.0]


def test_unknown_layout_is_rejected():
    with pytest.raises(ValueError, match="layout"):
        solve_tray_flows(REFERENCE_FLOW, 38.0, DEFAULT_PARAMS, "X")
