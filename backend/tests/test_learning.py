"""Hybrid physics + ML: the learned correction of the MPC's junction predictions."""

import numpy as np
import pytest

from control.mpc import MpcConfig, MpcSupervisor
from control.residual import FEATURE_NAMES, ResidualModel, residual_features
from physics.params import DEFAULT_PARAMS
from sim.closed_loop import ClosedLoopPlant
from sim.scenario import Scenario

NAMEPLATE_W = DEFAULT_PARAMS.rack.nameplate_power_w


def random_features(rng: np.random.Generator, n: int) -> np.ndarray:
    horizon = rng.uniform(5.0, 240.0, n)
    load = rng.uniform(0.4, 1.0, n) * NAMEPLATE_W
    return residual_features(horizon, load, 0.57 * NAMEPLATE_W, 1.0, NAMEPLATE_W)


class TestResidualModel:
    def test_learns_an_error_that_scales_with_power(self):
        rng = np.random.default_rng(7)
        model = ResidualModel()
        for _ in range(30):
            features = random_features(rng, 20)
            model.learn(features, 7.5 * features[:, 0] + rng.normal(0.0, 0.2, 20))
        assert model.trusted
        assert model.status().weights["load"] == pytest.approx(7.5, abs=0.6)
        assert model.rmse_hybrid_k < 0.1 * model.rmse_physics_k
        test = random_features(rng, 200)
        assert np.sqrt(np.mean((model.correction(test) - 7.5 * test[:, 0]) ** 2)) < 0.3

    def test_stays_in_shadow_mode_until_it_has_enough_samples(self):
        rng = np.random.default_rng(1)
        model = ResidualModel(min_samples=80)
        features = random_features(rng, 40)
        model.learn(features, 5.0 * features[:, 0])
        assert not model.trusted
        assert np.all(model.correction(features) == 0.0)
        # it still learns in the background
        assert model.status().weights["load"] > 0.0

    def test_noise_without_structure_is_never_applied(self):
        rng = np.random.default_rng(3)
        model = ResidualModel()
        for _ in range(30):
            model.learn(random_features(rng, 20), rng.normal(0.0, 1.0, 20))
        assert not model.trusted
        assert np.all(model.correction(random_features(rng, 10)) == 0.0)

    def test_features_do_not_depend_on_the_decision(self):
        # same horizon and load, whatever supply temperature or flow a candidate proposes
        features = residual_features(np.array([30.0, 120.0]), 120e3, 85e3, 1.2, NAMEPLATE_W)
        assert features.shape == (2, len(FEATURE_NAMES))
        assert features[1, 1] > features[0, 1]  # the horizon term grows along the plan


def run_mpc_after_thermal_interface_aging(apply_correction: bool) -> ClosedLoopPlant:
    scenario = Scenario()
    plant = ClosedLoopPlant(
        DEFAULT_PARAMS, MpcSupervisor(DEFAULT_PARAMS, MpcConfig(apply_learned_correction=apply_correction))
    )
    plant.initialise(scenario, warmup_s=300.0)
    scenario.tim_degradation = 0.4
    for second in range(700):
        if second == 300:
            scenario.schedule_burst(plant.t_s)
        plant.step(scenario)
    return plant


@pytest.fixture(scope="module")
def shadow() -> ClosedLoopPlant:
    return run_mpc_after_thermal_interface_aging(apply_correction=False)


class TestHybridMpc:
    def test_learned_correction_restores_margin_after_thermal_interface_aging(self, shadow):
        hybrid = run_mpc_after_thermal_interface_aging(apply_correction=True)
        learning = hybrid.supervisor.residual.status()
        assert learning.trusted
        assert learning.rmse_hybrid_k < 0.3 * learning.rmse_physics_k
        assert hybrid.totals.min_margin_k > shadow.totals.min_margin_k + 1.5
        assert hybrid.totals.throttle_s == 0.0
        assert hybrid.supervisor.last_plan.learned_correction_k > 3.0
        # it does not buy the margin with energy: knowing the error avoids over-reacting late
        assert hybrid.totals.cooling_kwh < 1.02 * shadow.totals.cooling_kwh

    def test_shadow_mode_learns_but_changes_nothing(self, shadow):
        plan = shadow.supervisor.last_plan
        assert plan.learned_correction_k == 0.0
        assert plan.learning["samples"] > 500 and not plan.learning["applied"]
