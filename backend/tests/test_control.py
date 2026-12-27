"""Closed-loop behaviour: regulatory loops, MPC economics and safety, look-ahead, fault detection."""

import copy

import numpy as np
import pytest

from ai.tools import ToolContext, diagnose_faults
from control.mpc import MpcConfig, MpcSupervisor
from control.pid import PIController
from physics.params import DEFAULT_PARAMS
from sim.closed_loop import ClosedLoopPlant, RunningTotals
from sim.counterfactual import CounterfactualSpec, run_counterfactual
from sim.pareto import SweepSpec, pareto_front, run_pareto_sweep
from sim.scenario import Scenario
from sim.twin import TwinSession


@pytest.fixture(scope="module")
def settled_twin() -> TwinSession:
    return TwinSession("test")


@pytest.fixture
def twin(settled_twin: TwinSession) -> TwinSession:
    return settled_twin.clone("test-copy")


def advance(twin: TwinSession, seconds: float) -> list[dict]:
    frames = []
    for _ in range(int(seconds / 5.0)):
        frames.append(twin.advance(5.0))
    return frames


class TestPIController:
    def test_anti_windup_recovers_immediately_after_saturation(self):
        pi = PIController(gain=1.0, integral_time_s=1.0, output_min=0.0, output_max=1.0)
        for _ in range(100):
            pi.update(setpoint=10.0, measurement=0.0, dt_s=1.0)  # long saturation at max
        assert pi.integral <= 1.0
        assert pi.update(setpoint=0.0, measurement=0.5, dt_s=1.0) < 1.0

    def test_bumpless_reset(self):
        pi = PIController(gain=0.3, integral_time_s=10.0, output_min=0.0, output_max=1.0, action="direct")
        pi.reset(0.42)
        assert pi.update(setpoint=30.0, measurement=30.0, dt_s=1.0) == pytest.approx(0.42)


class TestRegulatoryLoops:
    def test_baseline_holds_supply_and_dp_setpoints(self, settled_twin):
        baseline = settled_twin.snapshot()["plants"]["baseline"]
        assert baseline["t_supply"] == pytest.approx(32.0, abs=0.1)
        assert baseline["dp_bar"] == pytest.approx(3.0, abs=0.02)

    def test_mpc_flow_loop_tracks_setpoint(self, settled_twin):
        mpc = settled_twin.snapshot()["plants"]["mpc"]
        assert mpc["flow_lpm"] == pytest.approx(mpc["supervisor"]["flow_setpoint_lpm"], rel=0.02)


class TestMpc:
    def test_uses_less_cooling_power_with_margin(self, twin):
        frame = advance(twin, 120)[-1]
        baseline, mpc = frame["plants"]["baseline"], frame["plants"]["mpc"]
        assert mpc["cooling_kw"] < 0.7 * baseline["cooling_kw"]
        assert mpc["margin_k"] > 5.0
        assert mpc["ppue"] < baseline["ppue"]

    def test_prepares_for_scheduled_burst_and_stays_safe(self, twin):
        no_burst = twin.clone("no-burst")
        twin.apply_action("burst")
        frames = advance(twin, 55)  # the burst starts at +60 s
        quiet = advance(no_burst, 55)[-1]["plants"]["mpc"]["supervisor"]
        prepared = frames[-1]["plants"]["mpc"]["supervisor"]
        assert frames[-1]["scenario"]["burst"]["phase"] == "scheduled"
        # look-ahead: before any extra heat arrives, the plan differs from the no-burst twin by
        # keeping more flow or a colder supply target
        assert (prepared["flow_setpoint_lpm"] > quiet["flow_setpoint_lpm"] + 10.0
                or prepared["target_supply_c"] < quiet["target_supply_c"] - 0.5)

        frames = advance(twin, 300)
        assert min(f["plants"]["mpc"]["margin_k"] for f in frames) > 4.0
        assert all(f["plants"][name]["throttle"] == 1.0 for f in frames for name in ("baseline", "mpc"))

    def test_respects_actuator_ramp_limits(self, twin):
        twin.apply_action("burst")
        twin.apply_action("heatwave")
        previous = twin.snapshot()["plants"]["mpc"]["supervisor"]
        rounding = 0.011  # telemetry rounds setpoints to 0.01 K and 0.1 L/min
        for _ in range(60):
            current = twin.advance(5.0)["plants"]["mpc"]["supervisor"]
            assert abs(current["supply_setpoint_c"] - previous["supply_setpoint_c"]) <= 1.0 / 60.0 * 5.0 + rounding
            assert abs(current["flow_setpoint_lpm"] - previous["flow_setpoint_lpm"]) <= 60.0 / 60.0 * 5.0 + 0.11
            previous = current


class TestFaultDetection:
    def test_estimates_converge_to_injected_faults(self, twin):
        twin.apply_action("fouling")
        twin.apply_action("pump_degradation")
        frames = advance(twin, 150)
        for name in ("baseline", "mpc"):
            plant = frames[-1]["plants"][name]
            assert plant["fouling_est"] == pytest.approx(0.40, abs=0.05)
            assert plant["pump_health_est"] == pytest.approx(0.75, abs=0.03)
        raised = {(e["controller"], e["kind"]) for f in frames for e in f["events"] if e["state"] == "raised"}
        assert {("baseline", "hx_fouling"), ("mpc", "pump_degradation")} <= raised

    def test_no_false_alarms_when_healthy(self, twin):
        frames = advance(twin, 120)
        kinds = {e["kind"] for f in frames for e in f["events"]}
        assert not kinds & {"hx_fouling", "pump_degradation", "gpu_throttling"}


class TestHotSpots:
    def test_blocked_plate_raises_a_hot_spot_alarm_naming_the_tray(self, twin):
        twin.apply_action("cold_plate_blockage")
        frames = advance(twin, 90)
        raised = [e for f in frames for e in f["events"] if e["kind"] == "hot_spot" and e["state"] == "raised"]
        assert {e["controller"] for e in raised} == {"baseline", "mpc"}
        assert all("Tray 12 " in e["message"] for e in raised)
        for name in ("baseline", "mpc"):
            plant = frames[-1]["plants"][name]
            assert plant["hottest_tray"] == 12
            assert plant["tray_flow_lpm"][11] < 0.7 * np.mean(plant["tray_flow_lpm"])
            assert plant["hotspot_ratio_est"] > 1.2
        diagnosis = diagnose_faults(ToolContext(twin), {})["diagnosis"]
        for name in ("baseline", "mpc"):
            assert "cold_plate_flow_restriction" in [finding["fault"] for finding in diagnosis[name]]

    def test_mpc_keeps_the_hot_tray_out_of_throttling_through_a_burst(self, twin):
        twin.apply_action("cold_plate_blockage")
        advance(twin, 180)
        assert twin.snapshot()["plants"]["mpc"]["plan"]["contingency_ready"]
        twin.apply_action("burst")
        frames = advance(twin, 300)
        assert all(min(f["plants"][name]["tray_throttle"]) == 1.0 for f in frames for name in ("baseline", "mpc"))
        assert min(f["plants"]["mpc"]["margin_k"] for f in frames) > 1.0

    def test_contingency_check_buys_margin_on_a_degraded_rack(self):
        with_check = run_mpc_through_blockage_and_burst(MpcConfig())
        without = run_mpc_through_blockage_and_burst(MpcConfig(contingency=False))
        assert with_check.min_margin_k > without.min_margin_k + 1.5
        assert with_check.throttle_s == 0.0

    def test_contingency_check_is_nearly_free_on_a_healthy_rack(self, settled_twin):
        plain = ClosedLoopPlant(DEFAULT_PARAMS, MpcSupervisor(DEFAULT_PARAMS, MpcConfig(contingency=False)))
        plain.initialise(Scenario(), warmup_s=300.0)
        checked = settled_twin.clone("healthy").plants["mpc"]
        scenario = Scenario()
        for _ in range(120):
            plain.step(scenario)
            checked.step(scenario)
        assert checked.totals.cooling_kwh == pytest.approx(plain.totals.cooling_kwh, rel=0.03)


class TestDistrictHeatingModes:
    def test_booster_sells_more_high_grade_heat_and_books_its_electricity(self, twin):
        direct = advance(twin, 60)[-1]["plants"]
        twin.update_settings(None, None, None, None, dh_mode="booster")
        boosted = advance(twin, 120)[-1]["plants"]
        for name in ("baseline", "mpc"):
            plant = boosted[name]
            assert plant["dh_mode"] == "booster"
            assert plant["dh_kw"] == pytest.approx(plant["dh_source_kw"] + plant["heat_pump_kw"], abs=0.03)
            assert 2.0 < plant["heat_pump_cop"] < 7.0
            assert plant["dh_kw"] > direct[name]["dh_kw"]
            assert plant["ere"] < plant["ppue"]
        # a warmer source raises the heat pump's COP, and the MPC is free to run warmer than the baseline
        assert boosted["mpc"]["heat_pump_cop"] > boosted["baseline"]["heat_pump_cop"]


class TestModelMismatch:
    def test_learned_error_points_at_the_thermal_path(self, twin):
        twin.apply_action("tim_aging")
        advance(twin, 300)
        plan = twin.snapshot()["plants"]["mpc"]["plan"]
        assert plan["learning"]["applied"]
        assert plan["learned_correction_k"] > 2.0
        findings = diagnose_faults(ToolContext(twin), {})["diagnosis"]["mpc"]
        mismatch = next(finding for finding in findings if finding["fault"] == "model_mismatch")
        assert "thermal interface" in mismatch["evidence"]


def run_mpc_through_blockage_and_burst(config: MpcConfig) -> RunningTotals:
    scenario = Scenario()
    plant = ClosedLoopPlant(DEFAULT_PARAMS, MpcSupervisor(DEFAULT_PARAMS, config))
    plant.initialise(scenario, warmup_s=300.0)
    scenario.block_cold_plate()
    for _ in range(180):
        plant.step(scenario)
    scenario.schedule_burst(plant.t_s)
    for _ in range(300):
        plant.step(scenario)
    return plant.totals


def test_clone_is_independent(settled_twin):
    copy_a = settled_twin.clone("a")
    copy_a.apply_action("fouling")
    assert settled_twin.scenario.hx_fouling == 0.0
    assert copy.deepcopy(copy_a.scenario).hx_fouling == pytest.approx(0.4)


def test_counterfactual_pump_drop_reduces_delivered_flow():
    result = run_counterfactual(CounterfactualSpec(pump_efficiency_drop_pct=30.0, duration_s=300.0))
    baseline = result["results"]["baseline"]
    assert baseline["faulted"]["final_flow_lpm"] < 0.85 * baseline["nominal"]["final_flow_lpm"]
    assert baseline["faulted"]["pump_health_estimate"] == pytest.approx(0.70, abs=0.03)
    for controller in ("baseline", "mpc"):
        assert result["results"][controller]["faulted"]["throttle_s"] == 0.0


class TestPareto:
    def test_front_is_non_dominated(self):
        cost = np.array([1.0, 2.0, 3.0, 1.5, 2.5])
        peak = np.array([80.0, 70.0, 60.0, 82.0, 75.0])
        assert pareto_front(cost, peak, np.ones(5, dtype=bool)).tolist() == [0, 1, 2]

    def test_sweep_trade_off(self):
        result = run_pareto_sweep(SweepSpec(flows_lpm=(120.0, 200.0, 300.0), r_scales=(0.8, 1.2),
                                            supply_temps_c=(32.0, 40.0)))
        points = result["points"]
        front = [points[i] for i in result["frontier"]]
        assert front, "expected at least one feasible design"
        costs = [p["cooling_kw"] for p in front]
        peaks = [p["peak_t_chip_c"] for p in front]
        assert costs == sorted(costs)
        assert peaks == sorted(peaks, reverse=True)
        assert all(p["feasible"] for p in front)
