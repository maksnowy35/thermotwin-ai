from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Estimates:
    """Fault-detection estimates the supervisor may use (adaptive digital twin)."""

    pump_health: float = 1.0
    hx_fouling: float = 0.0
    # hottest tray's junction rise over the supply temperature, relative to the rack mean
    hotspot_ratio: float = 1.0


@dataclass(frozen=True)
class SupervisorContext:
    t_s: float
    dt_s: float
    t_dry_bulb_c: float
    t_wet_bulb_c: float
    # job-scheduler view of IT power: planned load at the requested future times
    load_forecast: Callable[[np.ndarray], np.ndarray]
    estimates: Estimates
    dh_mode: str = "direct"
