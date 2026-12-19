"""Residual-based fault detection: compare what the plant does with what a healthy plant would do.

* HX fouling: measured UA (duty / LMTD) against the clean-model UA at the same flows and
  temperatures. The injected +40 % resistance shows up as an index of ~0.40.
* Pump wear: invert the pump curve from measured flow, Δp and speed to get impeller health.
* Hot spots: every accelerator reports its junction temperature. A tray far above the rack median
  at equal power points at a starved or blocked cold plate; the ratio of the hottest tray's rise
  over supply to the mean rise tells the MPC how much hotter than the rack average to plan for.
Estimates are low-pass filtered and fed back to the MPC (adaptive twin); threshold crossings
with hysteresis become anomaly events.
"""

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass

from control.supervisor import Estimates
from physics.heat_exchanger import cdu_hx_ua, log_mean_temperature_difference
from physics.hydraulics import estimate_pump_health
from physics.params import TwinParams

logger = logging.getLogger(__name__)

ESTIMATE_TIME_CONSTANT_S = 20.0
MIN_DUTY_FOR_UA_W = 15e3
MIN_COLD_FLOW_FOR_UA_KG_S = 0.3
# below this mean junction rise over supply the hot-spot ratio is mostly sensor noise
MIN_RISE_FOR_HOTSPOT_RATIO_K = 3.0
MAX_HOTSPOT_RATIO = 3.0


@dataclass(frozen=True)
class FddSignals:
    q_hx_w: float
    t_return_c: float
    t_hx_hot_out_c: float
    t_facility_c: float
    t_hx_cold_out_c: float
    mass_flow_kg_s: float
    hx_cold_flow_kg_s: float
    flow_m3_s: float
    pump_rise_pa: float
    pump_speed: float
    thermal_margin_k: float
    throttle: float
    chiller_saturated: bool
    supply_deviation_k: float
    wue_l_per_kwh: float
    hottest_tray: int = 0
    # hottest junction minus the rack median
    hotspot_k: float = 0.0
    junction_rise_max_k: float = 0.0
    junction_rise_mean_k: float = 0.0
    throttled_trays: int = 0


@dataclass(frozen=True)
class AnomalyRule:
    kind: str
    severity: str
    is_raised: Callable[["FaultDetector", FddSignals], bool]
    is_cleared: Callable[["FaultDetector", FddSignals], bool]
    describe: Callable[["FaultDetector", FddSignals], tuple[str, float]]


def _throttling_message(signals: FddSignals) -> str:
    if signals.throttled_trays == 0:
        return "GPUs back at full power"
    where = f"tray {signals.hottest_tray + 1}" if signals.throttled_trays == 1 else f"{signals.throttled_trays} trays"
    return f"GPUs throttling on {where} (junction above limit), rack at {signals.throttle * 100:.1f} % of demand"


RULES = (
    AnomalyRule(
        "gpu_throttling", "critical",
        lambda d, s: s.throttled_trays > 0,
        lambda d, s: s.throttled_trays == 0,
        lambda d, s: (_throttling_message(s), s.throttle),
    ),
    AnomalyRule(
        "low_thermal_margin", "warning",
        lambda d, s: s.thermal_margin_k < 5.0,
        lambda d, s: s.thermal_margin_k > 6.0,
        lambda d, s: (f"Thermal margin to throttling down to {s.thermal_margin_k:.1f} K", s.thermal_margin_k),
    ),
    AnomalyRule(
        "hot_spot", "warning",
        lambda d, s: s.hotspot_k > 5.0,
        lambda d, s: s.hotspot_k < 3.0,
        lambda d, s: (f"Tray {s.hottest_tray + 1} runs {s.hotspot_k:.1f} K above the rack median at equal power "
                      "(starved or blocked cold plate)", s.hotspot_k),
    ),
    AnomalyRule(
        "hx_fouling", "warning",
        lambda d, s: d.hx_fouling_estimate > 0.20,
        lambda d, s: d.hx_fouling_estimate < 0.10,
        lambda d, s: (f"CDU heat exchanger UA {d.hx_fouling_estimate * 100:.0f} % below clean model (fouling)",
                      d.hx_fouling_estimate),
    ),
    AnomalyRule(
        "pump_degradation", "warning",
        lambda d, s: d.pump_health_estimate < 0.90,
        lambda d, s: d.pump_health_estimate > 0.95,
        lambda d, s: (f"Pump head at {d.pump_health_estimate * 100:.0f} % of curve (impeller wear / cavitation)",
                      d.pump_health_estimate),
    ),
    AnomalyRule(
        "plant_capacity_limit", "warning",
        lambda d, s: s.chiller_saturated or d.supply_deviation_timer_s > 30.0,
        lambda d, s: not s.chiller_saturated and s.supply_deviation_k < 0.5,
        lambda d, s: (f"Supply temperature {s.supply_deviation_k:+.1f} K off setpoint, cooling plant at its limit",
                      s.supply_deviation_k),
    ),
    AnomalyRule(
        "high_water_use", "info",
        lambda d, s: s.wue_l_per_kwh > 2.0,
        lambda d, s: s.wue_l_per_kwh < 1.5,
        lambda d, s: (f"Adiabatic spray running, WUE {s.wue_l_per_kwh:.2f} L/kWh", s.wue_l_per_kwh),
    ),
)


class FaultDetector:
    hx_fouling_estimate: float
    pump_health_estimate: float
    hotspot_ratio_estimate: float
    supply_deviation_timer_s: float

    def __init__(self, params: TwinParams, controller: str):
        self.params = params
        self.controller = controller
        self.hx_fouling_estimate = 0.0
        self.pump_health_estimate = 1.0
        self.hotspot_ratio_estimate = 1.0
        self.supply_deviation_timer_s = 0.0
        self.active: set[str] = set()

    def estimates(self) -> Estimates:
        return Estimates(
            pump_health=self.pump_health_estimate,
            hx_fouling=max(self.hx_fouling_estimate, 0.0),
            hotspot_ratio=self.hotspot_ratio_estimate,
        )

    def forget_events(self) -> None:
        self.active.clear()
        self.supply_deviation_timer_s = 0.0

    def update(self, t_s: float, dt_s: float, signals: FddSignals) -> list[dict]:
        self._update_estimates(dt_s, signals)
        if signals.supply_deviation_k > 1.5:
            self.supply_deviation_timer_s += dt_s
        else:
            self.supply_deviation_timer_s = 0.0
        return self._evaluate_rules(t_s, signals)

    def _update_estimates(self, dt_s: float, signals: FddSignals) -> None:
        blend = 1.0 - math.exp(-dt_s / ESTIMATE_TIME_CONSTANT_S)

        if signals.q_hx_w > MIN_DUTY_FOR_UA_W and signals.hx_cold_flow_kg_s > MIN_COLD_FLOW_FOR_UA_KG_S:
            lmtd = log_mean_temperature_difference(
                signals.t_return_c, signals.t_hx_hot_out_c, signals.t_facility_c, signals.t_hx_cold_out_c
            )
            if math.isfinite(lmtd) and lmtd > 0.3:
                ua_measured = signals.q_hx_w / lmtd
                ua_clean = float(cdu_hx_ua(signals.mass_flow_kg_s, signals.hx_cold_flow_kg_s, signals.t_return_c,
                                           signals.t_facility_c, self.params.cdu_hx))
                fouling_index = ua_clean / ua_measured - 1.0
                self.hx_fouling_estimate += blend * (fouling_index - self.hx_fouling_estimate)

        if signals.pump_speed > 0.2:
            health = estimate_pump_health(signals.flow_m3_s, signals.pump_rise_pa, signals.pump_speed,
                                          self.params.pump)
            self.pump_health_estimate += blend * (min(health, 1.2) - self.pump_health_estimate)

        if signals.junction_rise_mean_k > MIN_RISE_FOR_HOTSPOT_RATIO_K:
            ratio = signals.junction_rise_max_k / signals.junction_rise_mean_k
            ratio = min(max(ratio, 1.0), MAX_HOTSPOT_RATIO)
            self.hotspot_ratio_estimate += blend * (ratio - self.hotspot_ratio_estimate)

    def _evaluate_rules(self, t_s: float, signals: FddSignals) -> list[dict]:
        events = []
        for rule in RULES:
            is_active = rule.kind in self.active
            if not is_active and rule.is_raised(self, signals):
                self.active.add(rule.kind)
                events.append(self._event(t_s, rule, signals, "raised"))
            elif is_active and rule.is_cleared(self, signals):
                self.active.discard(rule.kind)
                events.append(self._event(t_s, rule, signals, "cleared"))
        return events

    def _event(self, t_s: float, rule: AnomalyRule, signals: FddSignals, state: str) -> dict:
        message, value = rule.describe(self, signals)
        if state == "cleared":
            message = f"Cleared: {message}"
        logger.info("[%s] %s %s at t=%.0f s: %s", self.controller, rule.kind, state, t_s, message)
        return {
            "t_s": round(t_s, 1),
            "controller": self.controller,
            "kind": rule.kind,
            "severity": rule.severity if state == "raised" else "info",
            "state": state,
            "message": message,
            "value": round(float(value), 4),
        }
