"""Mode A — legacy rule-based supervision.

Fixed TCS supply setpoint, constant-head pump (Δp held at 3 bar whatever the load) and a fixed
plant approach. Safe and simple, but it pumps and cools for the worst case all the time.
"""

from dataclasses import dataclass

from control.regulatory import Measurements, Setpoints
from control.supervisor import SupervisorContext


@dataclass(frozen=True)
class BaselineConfig:
    supply_c: float = 32.0
    dp_bar: float = 3.0
    # commissioned with margin so the supply setpoint holds at full rack load
    plant_approach_k: float = 4.0


class BaselineSupervisor:
    name = "baseline"
    label = "Baseline PID"

    def __init__(self, config: BaselineConfig | None = None):
        self.config = config or BaselineConfig()

    def initial_setpoints(self) -> Setpoints:
        return Setpoints(
            supply_c=self.config.supply_c,
            plant_supply_c=self.config.supply_c - self.config.plant_approach_k,
            pump_mode="dp",
            dp_bar=self.config.dp_bar,
        )

    def update(self, measured: Measurements, context: SupervisorContext) -> Setpoints:
        return self.initial_setpoints()

    def describe(self) -> dict:
        return {
            "supply_setpoint_c": self.config.supply_c,
            "dp_setpoint_bar": self.config.dp_bar,
            "plant_approach_k": self.config.plant_approach_k,
        }
