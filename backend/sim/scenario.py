"""Disturbances shared by both controllers of a twin session: IT load, weather, injected faults.

Both plants see exactly the same scenario, so every difference in the results comes from control.
The IT load has two layers: the *planned* load the job scheduler knows (what the MPC may forecast)
and a deterministic ripple on top that mimics synchronous training-step power swings.
The rack plumbing (manifold layout) lives here too, so a what-if on it applies to both plants.
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from physics.psychrometrics import wet_bulb_stull

DEFAULT_BASE_LOAD_KW = 85.0
DEFAULT_AMBIENT_C = 22.0
DEFAULT_RH_PCT = 50.0
# tray 12 of 18 (counted from the bottom): mid-rack, so the hot spot is clearly the blockage, not the manifold
DEFAULT_BLOCKED_TRAY = 11
DEFAULT_BLOCKAGE = 0.5
DEFAULT_TIM_DEGRADATION = 0.4
MANIFOLD_LAYOUTS = ("U", "Z")
DH_MODES = ("direct", "booster")


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


@dataclass(frozen=True)
class BurstEvent:
    start_s: float
    level_w: float
    duration_s: float
    ramp_up_s: float = 10.0
    ramp_down_s: float = 20.0

    @property
    def end_s(self) -> float:
        return self.start_s + self.duration_s

    def share(self, times_s: ArrayLike) -> np.ndarray:
        """0 before the job, 1 while it runs, smooth ramps at both ends."""
        t = np.asarray(times_s, dtype=float)
        rising = _smoothstep((t - self.start_s) / self.ramp_up_s)
        falling = 1.0 - _smoothstep((t - self.end_s) / self.ramp_down_s)
        return rising * falling


@dataclass(frozen=True)
class AmbientRamp:
    start_s: float
    duration_s: float
    from_c: float
    to_c: float
    from_rh: float
    to_rh: float

    def at(self, t_s: float) -> tuple[float, float]:
        progress = 1.0 if self.duration_s <= 0.0 else min(max((t_s - self.start_s) / self.duration_s, 0.0), 1.0)
        return (
            self.from_c + (self.to_c - self.from_c) * progress,
            self.from_rh + (self.to_rh - self.from_rh) * progress,
        )


class Scenario:
    def __init__(
        self,
        base_load_kw: float = DEFAULT_BASE_LOAD_KW,
        ambient_c: float = DEFAULT_AMBIENT_C,
        rh_pct: float = DEFAULT_RH_PCT,
    ):
        self.base_load_w = base_load_kw * 1e3
        self.nominal_ambient_c = ambient_c
        self.nominal_rh_pct = rh_pct
        self.ambient_ramp = AmbientRamp(0.0, 0.0, ambient_c, ambient_c, rh_pct, rh_pct)
        self.heatwave_active = False
        self.burst: BurstEvent | None = None
        self.hx_fouling = 0.0
        self.pump_health = 1.0
        self.manifold_layout = "U"
        # which district-heating network the recovered heat goes to (plant equipment, shared by both plants)
        self.dh_mode = "direct"
        # one tray's cold plates with part of their micro-channels blocked (debris, corrosion products)
        self.blocked_tray: int | None = None
        self.blockage = 0.0
        # thermal interface material aged on every package (pump-out / dry-out): extra die-to-plate
        # resistance that no model parameter or fault residual knows about
        self.tim_degradation = 0.0

    # --- signals -------------------------------------------------------------------------
    def planned_it_power_w(self, times_s: ArrayLike) -> np.ndarray:
        t = np.asarray(times_s, dtype=float)
        planned = np.full_like(t, self.base_load_w)
        if self.burst is not None:
            planned = planned + (self.burst.level_w - self.base_load_w) * self.burst.share(t)
        return planned

    def it_demand_w(self, t_s: float) -> float:
        burst_share = float(self.burst.share(t_s)) if self.burst is not None else 0.0
        idle_ripple = 0.020 * math.sin(2.0 * math.pi * t_s / 47.0) + 0.012 * math.sin(2.0 * math.pi * t_s / 13.0 + 1.3)
        training_ripple = 0.015 * math.sin(2.0 * math.pi * t_s / 8.5)
        ripple = (1.0 - burst_share) * idle_ripple + burst_share * training_ripple
        return float(self.planned_it_power_w(t_s)) * (1.0 + ripple)

    def ambient(self, t_s: float) -> tuple[float, float, float]:
        t_db, rh = self.ambient_ramp.at(t_s)
        return t_db, rh, float(wet_bulb_stull(t_db, rh))

    def tray_blockage(self, n_trays: int) -> tuple[float, ...]:
        blockage = [0.0] * n_trays
        if self.blocked_tray is not None and self.blocked_tray < n_trays:
            blockage[self.blocked_tray] = self.blockage
        return tuple(blockage)

    # --- operator actions ------------------------------------------------------------------
    def schedule_burst(self, now_s: float, level_kw: float = 150.0, lead_s: float = 60.0,
                       duration_s: float = 900.0) -> None:
        self.burst = BurstEvent(start_s=now_s + lead_s, level_w=level_kw * 1e3, duration_s=duration_s)

    def end_burst(self, now_s: float) -> None:
        if self.burst is None:
            return
        if now_s < self.burst.start_s:
            self.burst = None
            return
        self.burst = BurstEvent(self.burst.start_s, self.burst.level_w, max(now_s - self.burst.start_s, 0.0))

    def start_heatwave(self, now_s: float, peak_c: float = 38.0, rh_pct: float = 35.0, ramp_s: float = 120.0) -> None:
        t_db, rh = self.ambient_ramp.at(now_s)
        self.ambient_ramp = AmbientRamp(now_s, ramp_s, t_db, peak_c, rh, rh_pct)
        self.heatwave_active = True

    def end_heatwave(self, now_s: float, ramp_s: float = 120.0) -> None:
        t_db, rh = self.ambient_ramp.at(now_s)
        self.ambient_ramp = AmbientRamp(now_s, ramp_s, t_db, self.nominal_ambient_c, rh, self.nominal_rh_pct)
        self.heatwave_active = False

    def set_nominal_ambient(self, now_s: float, ambient_c: float, rh_pct: float, ramp_s: float = 30.0) -> None:
        self.nominal_ambient_c, self.nominal_rh_pct = ambient_c, rh_pct
        if not self.heatwave_active:
            t_db, rh = self.ambient_ramp.at(now_s)
            self.ambient_ramp = AmbientRamp(now_s, ramp_s, t_db, ambient_c, rh, rh_pct)

    def set_base_load(self, base_load_kw: float) -> None:
        self.base_load_w = base_load_kw * 1e3

    def block_cold_plate(self, blockage: float = DEFAULT_BLOCKAGE, tray: int = DEFAULT_BLOCKED_TRAY) -> None:
        self.blocked_tray = tray
        self.blockage = min(max(blockage, 0.0), 0.9)

    def set_manifold_layout(self, layout: str) -> None:
        if layout not in MANIFOLD_LAYOUTS:
            raise ValueError(f"unknown manifold layout {layout!r}")
        self.manifold_layout = layout

    def set_dh_mode(self, mode: str) -> None:
        if mode not in DH_MODES:
            raise ValueError(f"unknown district-heating mode {mode!r}")
        self.dh_mode = mode

    def clear_faults(self) -> None:
        self.hx_fouling = 0.0
        self.pump_health = 1.0
        self.blocked_tray = None
        self.blockage = 0.0
        self.tim_degradation = 0.0

    def clear_all(self, now_s: float) -> None:
        self.end_burst(now_s)
        if self.heatwave_active:
            self.end_heatwave(now_s)
        self.clear_faults()

    def status(self, now_s: float) -> dict:
        burst_status = None
        if self.burst is not None and now_s < self.burst.end_s + self.burst.ramp_down_s:
            phase = "scheduled" if now_s < self.burst.start_s else "running"
            burst_status = {
                "phase": phase,
                "starts_in_s": round(max(self.burst.start_s - now_s, 0.0), 1),
                "remaining_s": round(max(self.burst.end_s - now_s, 0.0), 1),
                "level_kw": round(self.burst.level_w / 1e3, 1),
            }
        blocked = None
        if self.blocked_tray is not None and self.blockage > 0.0:
            blocked = {"tray": self.blocked_tray + 1, "blocked_pct": round(100.0 * self.blockage, 1)}
        return {
            "burst": burst_status,
            "heatwave": self.heatwave_active,
            "hx_fouling": round(self.hx_fouling, 3),
            "pump_health": round(self.pump_health, 3),
            "blocked_cold_plate": blocked,
            "tim_degradation": round(self.tim_degradation, 3),
            "manifold": self.manifold_layout,
            "dh_mode": self.dh_mode,
            "base_load_kw": round(self.base_load_w / 1e3, 1),
            "nominal_ambient_c": round(self.nominal_ambient_c, 1),
            "nominal_rh_pct": round(self.nominal_rh_pct, 1),
        }
