"""Annual evaluation over the typical year: consistency of the steady states and the yearly totals."""

import numpy as np
import pytest

from physics.params import DEFAULT_PARAMS
from sim.annual import (
    BASE_LOAD_W,
    TRAINING_LOAD_W,
    AnnualSpec,
    it_load_profile,
    run_annual,
    steady_operating_points,
)


@pytest.fixture(scope="module")
def direct():
    return run_annual(AnnualSpec(dh_mode="direct"))


@pytest.fixture(scope="module")
def booster():
    return run_annual(AnnualSpec(dh_mode="booster"))


@pytest.mark.parametrize("share", [0.2, 0.4, 0.7])
def test_load_profile_hits_the_training_share(share):
    load = it_load_profile(share, seed=11)
    training = load >= TRAINING_LOAD_W
    assert abs(training.mean() - share) < 0.06
    assert np.all(np.abs(load[~training] / BASE_LOAD_W - 1.0) <= 0.04 + 1e-12)


def test_steady_points_close_the_energy_balance():
    rng = np.random.default_rng(4)
    supply = rng.uniform(28.0, 44.0, 200)
    points = steady_operating_points(
        supply, rng.uniform(120.0, 330.0, 200), supply - 3.0, rng.uniform(85e3, 150e3, 200),
        rng.uniform(-10.0, 25.0, 200), rng.uniform(-11.0, 18.0, 200), DEFAULT_PARAMS, "direct",
    )
    feasible = points["feasible"]
    assert feasible.mean() > 0.5
    # what the CDU takes from the rack (IT heat + pump work) leaves through the plant
    assert np.allclose(points["rejected_w"][feasible], points["q_hx_w"][feasible], rtol=1e-6)


def test_mpc_steady_optimum_beats_the_baseline_and_keeps_its_margin(direct):
    base, mpc = direct["baseline"]["totals"], direct["mpc"]["totals"]
    assert mpc["cooling_mwh"] < 0.6 * base["cooling_mwh"]
    assert mpc["cost_k"] < base["cost_k"]
    assert mpc["min_margin_k"] >= 5.0
    assert base["unmet_hours"] == mpc["unmet_hours"] == 0
    # warmer water sells more heat into the low-temperature network
    assert mpc["heat_sold_mwh"] > base["heat_sold_mwh"]


def test_totals_agree_with_months_and_definitions(direct):
    for policy in ("baseline", "mpc"):
        totals, monthly = direct[policy]["totals"], direct[policy]["monthly"]
        assert sum(monthly["cooling_mwh"]) == pytest.approx(totals["cooling_mwh"], abs=0.01)
        assert sum(monthly["heat_sold_mwh"]) == pytest.approx(totals["heat_sold_mwh"], abs=0.01)
        assert totals["ppue"] == pytest.approx(1.0 + totals["cooling_mwh"] / totals["it_mwh"], abs=1e-4)
        assert len(direct[policy]["daily"]["cooling_kwh"]) == 365
        duration = np.array(direct[policy]["supply_duration_c"])
        assert len(duration) == 365 and np.all(np.diff(duration) <= 0.0)


def test_baseline_supply_only_floats_where_the_cdu_runs_short(direct):
    supply = np.array(direct["baseline"]["daily"]["supply_c"])
    assert supply.min() == pytest.approx(32.0)
    assert supply.max() < 32.6


def test_mpc_runs_warm_water_except_during_training(direct):
    # without a training job the margin allows the warmest grid point; jobs pull the supply down
    duration = direct["mpc"]["supply_duration_c"]
    assert duration[0] == pytest.approx(44.0)
    assert duration[-1] < 38.0
    assert np.mean(direct["mpc"]["daily"]["supply_c"]) > np.mean(direct["baseline"]["daily"]["supply_c"]) + 5.0


def test_booster_sells_more_heat_and_lowers_ere(direct, booster):
    for policy in ("baseline", "mpc"):
        assert booster[policy]["totals"]["heat_sold_mwh"] > direct[policy]["totals"]["heat_sold_mwh"]
        assert booster[policy]["totals"]["heat_pump_mwh"] > 0.0 == direct[policy]["totals"]["heat_pump_mwh"]
        assert booster[policy]["totals"]["ere"] < direct[policy]["totals"]["ere"]
    # a warmer source needs less compressor work for the same network
    assert booster["mpc"]["totals"]["heat_pump_mwh"] < booster["baseline"]["totals"]["heat_pump_mwh"]


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="district-heating mode"):
        run_annual(AnnualSpec(dh_mode="steam"))
