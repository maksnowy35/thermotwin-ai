"""A twin session: one shared scenario driving the baseline and the MPC plant side by side."""

import copy
import logging
import threading
import time
from collections import deque

from control.baseline import BaselineSupervisor
from control.mpc import MpcSupervisor
from physics.params import DEFAULT_PARAMS, TwinParams
from sim.closed_loop import ClosedLoopPlant
from sim.scenario import (
    DEFAULT_AMBIENT_C,
    DEFAULT_BASE_LOAD_KW,
    DEFAULT_BLOCKAGE,
    DEFAULT_RH_PCT,
    DEFAULT_TIM_DEGRADATION,
    Scenario,
)

logger = logging.getLogger(__name__)

CONTROL_DT_S = 1.0
HISTORY_FRAMES = 720
CONTROLLERS = ("baseline", "mpc")


class TwinSession:
    def __init__(
        self,
        session_id: str,
        params: TwinParams = DEFAULT_PARAMS,
        base_load_kw: float = DEFAULT_BASE_LOAD_KW,
        ambient_c: float = DEFAULT_AMBIENT_C,
        rh_pct: float = DEFAULT_RH_PCT,
    ):
        started = time.perf_counter()
        self.id = session_id
        self.params = params
        self.scenario = Scenario(base_load_kw, ambient_c, rh_pct)
        self.plants = {
            "baseline": ClosedLoopPlant(params, BaselineSupervisor(), CONTROL_DT_S),
            "mpc": ClosedLoopPlant(params, MpcSupervisor(params), CONTROL_DT_S),
        }
        for plant in self.plants.values():
            plant.initialise(self.scenario)
        self.t_s = 0.0
        self.speed = 10.0
        self.created_at = time.time()
        self.last_seen = self.created_at
        self.history: deque[dict] = deque(maxlen=HISTORY_FRAMES)
        self.anomalies: deque[dict] = deque(maxlen=300)
        self.lock = threading.Lock()
        self._time_debt_s = 0.0
        self._event_seq = 0
        logger.info("twin %s initialised in %.2f s", session_id, time.perf_counter() - started)

    def clone(self, session_id: str) -> "TwinSession":
        """Cheap copy of an already settled twin (avoids re-running the warm-up)."""
        with self.lock:
            twin = copy.copy(self)
            twin.scenario = copy.deepcopy(self.scenario)
            twin.plants = copy.deepcopy(self.plants)
        twin.id = session_id
        twin.history = deque(maxlen=HISTORY_FRAMES)
        twin.anomalies = deque(maxlen=300)
        twin.lock = threading.Lock()
        twin.created_at = twin.last_seen = time.time()
        return twin

    def advance(self, dt_sim_s: float) -> dict:
        with self.lock:
            self._time_debt_s += dt_sim_s
            steps = int(self._time_debt_s / CONTROL_DT_S)
            self._time_debt_s -= steps * CONTROL_DT_S
            events: list[dict] = []
            for _ in range(steps):
                for plant in self.plants.values():
                    events.extend(plant.step(self.scenario, scenario_time_s=self.t_s))
                self.t_s += CONTROL_DT_S
            for event in events:
                self._event_seq += 1
                event["seq"] = self._event_seq
                self.anomalies.append(event)
            frame = self._frame(events)
            self.history.append(self._compact(frame))
            self.last_seen = time.time()
            return frame

    def snapshot(self) -> dict:
        with self.lock:
            return self._frame([])

    def apply_action(self, action: str, value: float | None = None) -> dict:
        with self.lock:
            now = self.t_s
            scenario = self.scenario
            if action == "burst":
                scenario.schedule_burst(now, level_kw=value or 150.0)
            elif action == "end_burst":
                scenario.end_burst(now)
            elif action == "heatwave":
                scenario.start_heatwave(now, peak_c=value or 38.0)
            elif action == "end_heatwave":
                scenario.end_heatwave(now)
            elif action == "fouling":
                scenario.hx_fouling = 0.40 if value is None else value
            elif action == "pump_degradation":
                scenario.pump_health = 0.75 if value is None else value
            elif action == "cold_plate_blockage":
                scenario.block_cold_plate(DEFAULT_BLOCKAGE if value is None else value)
            elif action == "tim_aging":
                scenario.tim_degradation = DEFAULT_TIM_DEGRADATION if value is None else min(max(value, 0.0), 2.0)
            elif action == "clear_faults":
                scenario.clear_faults()
            elif action == "clear_all":
                scenario.clear_all(now)
            else:
                raise ValueError(f"unknown action: {action}")
            logger.info("twin %s action %s (%s) at t=%.0f s", self.id, action, value, now)
            return scenario.status(now)

    def update_settings(self, base_load_kw: float | None, ambient_c: float | None, rh_pct: float | None,
                        speed: float | None, manifold: str | None = None, mpc_learning: bool | None = None,
                        dh_mode: str | None = None) -> None:
        with self.lock:
            if manifold is not None:
                self.scenario.set_manifold_layout(manifold)
            if dh_mode is not None:
                self.scenario.set_dh_mode(dh_mode)
            if mpc_learning is not None:
                # off = shadow mode: the MPC keeps learning its error but does not use it
                self._mpc_supervisor().apply_learned_correction = mpc_learning
            if base_load_kw is not None:
                self.scenario.set_base_load(base_load_kw)
            if ambient_c is not None or rh_pct is not None:
                self.scenario.set_nominal_ambient(
                    self.t_s,
                    ambient_c if ambient_c is not None else self.scenario.nominal_ambient_c,
                    rh_pct if rh_pct is not None else self.scenario.nominal_rh_pct,
                )
            if speed is not None:
                self.speed = speed

    @property
    def mpc_learning(self) -> bool:
        return bool(self._mpc_supervisor().apply_learned_correction)

    def _mpc_supervisor(self) -> MpcSupervisor:
        supervisor = self.plants["mpc"].supervisor
        assert isinstance(supervisor, MpcSupervisor)
        return supervisor

    def summary(self) -> dict:
        with self.lock:
            baseline = self.plants["baseline"].totals
            mpc = self.plants["mpc"].totals
            saving = baseline.cooling_kwh - mpc.cooling_kwh
            return {
                "session_id": self.id,
                "sim_duration_s": round(self.t_s, 1),
                "scenario": self.scenario.status(self.t_s),
                "baseline": baseline.to_dict(),
                "mpc": mpc.to_dict(),
                "cooling_energy_saving_kwh": round(saving, 4),
                "cooling_energy_saving_pct": round(100.0 * saving / baseline.cooling_kwh, 2)
                if baseline.cooling_kwh > 0 else 0.0,
                "cost_saving": round(baseline.cost - mpc.cost, 4),
            }

    def _frame(self, events: list[dict]) -> dict:
        t_db, rh, t_wb = self.scenario.ambient(self.t_s)
        reference = self.plants["baseline"]
        return {
            "session_id": self.id,
            "t_s": round(self.t_s, 1),
            "speed": self.speed,
            "env": {
                "t_db_c": round(t_db, 2),
                "rh_pct": round(rh, 1),
                "t_wb_c": round(t_wb, 2),
                "it_demand_kw": round(self.scenario.it_demand_w(self.t_s) / 1e3, 2),
                "planned_kw": round(float(self.scenario.planned_it_power_w(self.t_s)) / 1e3, 2),
                "dh_demand_kw": reference.telemetry(include_plan=False)["dh_demand_kw"],
            },
            "scenario": self.scenario.status(self.t_s),
            "mpc_learning": self.mpc_learning,
            "plants": {name: plant.telemetry() for name, plant in self.plants.items()},
            "events": events,
        }

    @staticmethod
    def _compact(frame: dict) -> dict:
        keep = ("t_chip", "t_supply", "t_return", "t_supply_sp", "t_facility", "flow_lpm", "dp_bar", "cooling_kw",
                "ppue", "wue", "margin_k", "cost_per_h", "dh_kw", "chiller_kw", "pump_kw", "fan_kw", "it_kw", "valve")
        return {
            "t_s": frame["t_s"],
            "env": frame["env"],
            "plants": {name: {k: tel[k] for k in keep} for name, tel in frame["plants"].items()},
        }
