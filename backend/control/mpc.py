"""Mode B — model predictive supervisor ("AI MPC").

Every `period_s` it looks `horizon_s` ahead using the job scheduler's planned IT load, simulates
~115 candidate (supply temperature, flow) targets through the vectorised physics surrogate, and
keeps the cheapest one that holds a junction-temperature margin over the whole horizon. Targets
are approached at actuator ramp limits (Jadhav & Liu 2026: ramp constraints matter in practice).

Objective per candidate: cooling electricity + spray water − sold district heat [$ / h], plus a
small risk term that discourages sitting exactly on the margin and a move penalty against chatter.
"""

import logging
import time
from dataclasses import dataclass

import numpy as np

from control.regulatory import Measurements, Setpoints
from control.supervisor import SupervisorContext
from control.surrogate import CoolingSurrogate, SurrogateInputs, SurrogateResult
from physics.hydraulics import solve_operating_point
from physics.params import LPM_PER_M3_S, TwinParams

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MpcConfig:
    period_s: float = 10.0
    horizon_s: float = 240.0
    step_s: float = 5.0
    supply_min_c: float = 26.0
    supply_max_c: float = 44.0
    flow_min_lpm: float = 100.0
    flow_max_lpm: float = 330.0
    supply_ramp_k_per_min: float = 1.0
    flow_ramp_lpm_per_min: float = 60.0
    min_margin_k: float = 5.0
    max_return_c: float = 58.0
    risk_weight_per_h: float = 0.4
    risk_scale_k: float = 3.0
    move_weight_per_h: float = 0.01
    design_plant_approach_k: float = 3.0
    max_plant_approach_k: float = 8.0


@dataclass(frozen=True)
class MpcPlan:
    solved_at_s: float
    target_supply_c: float
    target_flow_lpm: float
    horizon_s: np.ndarray
    t_chip_c: np.ndarray
    cooling_kw: np.ndarray
    supply_setpoint_c: np.ndarray
    planned_load_kw: np.ndarray
    cost_per_h: float
    min_margin_k: float
    feasible: bool
    candidates: int
    solve_ms: float
    chip_bias_k: float = 0.0

    def to_dict(self) -> dict:
        return {
            "solved_at_s": round(self.solved_at_s, 1),
            "target_supply_c": round(self.target_supply_c, 2),
            "target_flow_lpm": round(self.target_flow_lpm, 1),
            "horizon_s": self.horizon_s.round(1).tolist(),
            "t_chip_c": self.t_chip_c.round(2).tolist(),
            "cooling_kw": self.cooling_kw.round(2).tolist(),
            "supply_setpoint_c": self.supply_setpoint_c.round(2).tolist(),
            "planned_load_kw": self.planned_load_kw.round(1).tolist(),
            "cost_per_h": round(self.cost_per_h, 4),
            "min_margin_k": round(self.min_margin_k, 2),
            "feasible": self.feasible,
            "candidates": self.candidates,
            "solve_ms": round(self.solve_ms, 1),
            "chip_bias_k": round(self.chip_bias_k, 2),
        }


class MpcSupervisor:
    name = "mpc"
    label = "AI MPC"

    def __init__(self, params: TwinParams, config: MpcConfig | None = None):
        self.params = params
        self.config = config or MpcConfig()
        self.surrogate = CoolingSurrogate(params, self.config.step_s)
        self.supply_setpoint_c = 34.0
        self.flow_setpoint_lpm = 200.0
        self.target_supply_c = self.supply_setpoint_c
        self.target_flow_lpm = self.flow_setpoint_lpm
        self.plant_offset_k = self.config.design_plant_approach_k
        # offset-free MPC: measured-minus-predicted junction temperature, added to future predictions
        self.chip_bias_k = 0.0
        self.last_plan: MpcPlan | None = None
        self._next_solve_s = 0.0

    def initial_setpoints(self) -> Setpoints:
        return self._setpoints()

    def initialise(self, measured: Measurements, context: SupervisorContext) -> None:
        """Jump straight to the steady-state optimum (no ramp limits) before the run starts."""
        plan = self._solve(measured, context, ramp_limited=False)
        self.supply_setpoint_c = self.target_supply_c = plan.target_supply_c
        self.flow_setpoint_lpm = self.target_flow_lpm = plan.target_flow_lpm
        self.last_plan = plan
        self._next_solve_s = context.t_s + self.config.period_s

    def hold_plan_until(self, t_s: float) -> None:
        """Skip re-planning until `t_s` (used while the plant settles at start-up)."""
        self._next_solve_s = t_s

    def update(self, measured: Measurements, context: SupervisorContext) -> Setpoints:
        if context.t_s >= self._next_solve_s:
            self._update_bias(measured, context.t_s)
            plan = self._solve(measured, context, ramp_limited=True)
            self.target_supply_c, self.target_flow_lpm = plan.target_supply_c, plan.target_flow_lpm
            self.last_plan = plan
            self._next_solve_s = context.t_s + self.config.period_s

        self._ramp_setpoints(context.dt_s)
        self._adapt_plant_offset(measured, context.dt_s)
        return self._setpoints()

    def describe(self) -> dict:
        return {
            "supply_setpoint_c": round(self.supply_setpoint_c, 2),
            "flow_setpoint_lpm": round(self.flow_setpoint_lpm, 1),
            "target_supply_c": round(self.target_supply_c, 2),
            "target_flow_lpm": round(self.target_flow_lpm, 1),
            "plant_approach_k": round(self.plant_offset_k, 2),
        }

    def _setpoints(self) -> Setpoints:
        return Setpoints(
            supply_c=self.supply_setpoint_c,
            plant_supply_c=self.supply_setpoint_c - self.plant_offset_k,
            pump_mode="flow",
            flow_lpm=self.flow_setpoint_lpm,
        )

    def _ramp_setpoints(self, dt_s: float) -> None:
        config = self.config
        max_dt = config.supply_ramp_k_per_min / 60.0 * dt_s
        max_df = config.flow_ramp_lpm_per_min / 60.0 * dt_s
        self.supply_setpoint_c += float(np.clip(self.target_supply_c - self.supply_setpoint_c, -max_dt, max_dt))
        self.flow_setpoint_lpm += float(np.clip(self.target_flow_lpm - self.flow_setpoint_lpm, -max_df, max_df))

    def _update_bias(self, measured: Measurements, t_s: float) -> None:
        plan = self.last_plan
        if plan is None:
            return
        elapsed = t_s - plan.solved_at_s
        if elapsed <= 0.0 or elapsed > plan.horizon_s[-1]:
            return
        raw_prediction = float(np.interp(elapsed, plan.horizon_s, plan.t_chip_c)) - plan.chip_bias_k
        error = measured.t_chip_c - raw_prediction
        self.chip_bias_k = float(np.clip(0.5 * self.chip_bias_k + 0.5 * error, -2.0, 5.0))

    def _adapt_plant_offset(self, measured: Measurements, dt_s: float) -> None:
        # supply-temperature reset: if the CDU valve is wide open and still short, the facility
        # water must come colder (fouled HX, high load); relax back once the valve has headroom
        config = self.config
        if measured.valve_position > 0.97 and measured.t_supply_c > self.supply_setpoint_c + 0.3:
            self.plant_offset_k = min(self.plant_offset_k + 0.03 * dt_s, config.max_plant_approach_k)
        elif measured.valve_position < 0.85:
            self.plant_offset_k = max(self.plant_offset_k - 0.01 * dt_s, config.design_plant_approach_k)

    def _solve(self, measured: Measurements, context: SupervisorContext, ramp_limited: bool) -> MpcPlan:
        started = time.perf_counter()
        config = self.config
        n_steps = int(config.horizon_s / config.step_s)
        horizon = config.step_s * np.arange(1, n_steps + 1)
        load_w = np.asarray(context.load_forecast(context.t_s + horizon), dtype=float)

        max_flow_lpm = min(
            config.flow_max_lpm,
            LPM_PER_M3_S * solve_operating_point(
                self.params.pump.max_speed, context.estimates.pump_health, measured.t_supply_c,
                self.params.hydraulics, self.params.pump,
            ),
        )
        inputs = SurrogateInputs(
            t_chip_c=measured.t_chip_c,
            t_return_c=measured.t_return_c,
            t_supply_c=measured.t_supply_c,
            t_facility_c=measured.t_facility_c,
            supply_setpoint_now_c=self.supply_setpoint_c,
            flow_setpoint_now_lpm=min(self.flow_setpoint_lpm, max_flow_lpm),
            plant_offset_k=self.plant_offset_k,
            load_w=load_w,
            t_dry_bulb_c=context.t_dry_bulb_c,
            t_wet_bulb_c=context.t_wet_bulb_c,
            pump_health=context.estimates.pump_health,
            hx_fouling=context.estimates.hx_fouling,
        )
        ramps = (
            (config.supply_ramp_k_per_min / 60.0, config.flow_ramp_lpm_per_min / 60.0) if ramp_limited else (1e3, 1e5)
        )
        flow_high = max(config.flow_min_lpm + 10.0, max_flow_lpm)

        coarse_supply, coarse_flow = np.meshgrid(
            np.linspace(config.supply_min_c, config.supply_max_c, 10), np.linspace(config.flow_min_lpm, flow_high, 9)
        )
        best, _coarse_result, _coarse_scores = self._evaluate(inputs, coarse_supply.ravel(), coarse_flow.ravel(),
                                                            ramps, max_flow_lpm)
        fine_supply, fine_flow = np.meshgrid(
            np.clip(coarse_supply.ravel()[best] + np.linspace(-1.0, 1.0, 5), config.supply_min_c, config.supply_max_c),
            np.clip(coarse_flow.ravel()[best] + np.linspace(-25.0, 25.0, 5), config.flow_min_lpm, flow_high),
        )
        supply_all = np.concatenate([coarse_supply.ravel(), fine_supply.ravel()])
        flow_all = np.concatenate([coarse_flow.ravel(), fine_flow.ravel()])
        best, result, scores = self._evaluate(inputs, supply_all, flow_all, ramps, max_flow_lpm)

        t_chip_best = result.t_chip_c[best] + self.chip_bias_k
        min_margin = float(self.params.rack.t_throttle_c - t_chip_best.max())
        plan = MpcPlan(
            solved_at_s=context.t_s,
            target_supply_c=float(supply_all[best]),
            target_flow_lpm=float(min(flow_all[best], max_flow_lpm)),
            horizon_s=horizon,
            t_chip_c=t_chip_best,
            cooling_kw=result.cooling_w[best] / 1000.0,
            supply_setpoint_c=result.supply_setpoint_c[best],
            planned_load_kw=load_w / 1000.0,
            cost_per_h=float(result.cost_per_h[best].mean()),
            min_margin_k=min_margin,
            feasible=bool(scores["violation"][best] <= 0.0),
            candidates=len(supply_all),
            solve_ms=(time.perf_counter() - started) * 1000.0,
            chip_bias_k=self.chip_bias_k,
        )
        if not plan.feasible:
            logger.warning("MPC found no candidate keeping %.1f K margin; best margin %.2f K",
                           config.min_margin_k, min_margin)
        return plan

    def _evaluate(
        self,
        inputs: SurrogateInputs,
        supply_targets: np.ndarray,
        flow_targets: np.ndarray,
        ramps: tuple[float, float],
        max_flow_lpm: float,
    ) -> tuple[int, SurrogateResult, dict[str, np.ndarray]]:
        config = self.config
        result = self.surrogate.simulate(inputs, supply_targets, flow_targets, ramps[0], ramps[1], max_flow_lpm)
        t_limit = self.params.rack.t_throttle_c - config.min_margin_k
        t_chip = result.t_chip_c + self.chip_bias_k
        violation = np.maximum(
            np.maximum((t_chip - t_limit).max(axis=1), (result.t_return_c - config.max_return_c).max(axis=1)),
            0.0,
        )
        margin = self.params.rack.t_throttle_c - t_chip
        energy_cost = result.cost_per_h.mean(axis=1)
        risk = config.risk_weight_per_h * np.exp(-margin / config.risk_scale_k).mean(axis=1)
        moves = config.move_weight_per_h * (
            np.abs(supply_targets - inputs.supply_setpoint_now_c)
            + np.abs(flow_targets - inputs.flow_setpoint_now_lpm) / 50.0
        )
        objective = energy_cost + risk + moves

        feasible = violation <= 0.0
        if np.any(feasible):
            best = int(np.argmin(np.where(feasible, objective, np.inf)))
        else:
            best = int(np.argmin(violation + 1e-6 * objective))
        return best, result, {"violation": violation, "objective": objective}
