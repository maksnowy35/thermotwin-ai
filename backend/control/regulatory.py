"""Regulatory layer shared by both strategies: the loops a CDU PLC actually runs.

Supervisors (baseline rules or MPC) only hand down setpoints; this layer turns them into valve
position and VFD speed. Keeping it identical for both modes makes the comparison fair: any
difference in energy comes from the setpoints, not from a better-tuned inner loop.
"""

from dataclasses import dataclass
from typing import Literal

from control.pid import PIController
from physics.params import TwinParams

PumpMode = Literal["dp", "flow"]


@dataclass(frozen=True)
class Setpoints:
    supply_c: float
    plant_supply_c: float
    pump_mode: PumpMode
    dp_bar: float = 3.0
    flow_lpm: float = 230.0


@dataclass(frozen=True)
class Measurements:
    t_s: float
    # hottest junction in the rack (what throttles first) and the rack average
    t_chip_c: float
    t_chip_mean_c: float
    t_return_c: float
    t_supply_c: float
    t_facility_c: float
    t_facility_return_c: float
    flow_lpm: float
    dp_bar: float
    pump_speed: float
    valve_position: float
    it_power_w: float
    q_hx_w: float
    throttle: float


@dataclass(frozen=True)
class Actuation:
    valve_position: float
    pump_speed: float
    plant_setpoint_c: float


class RegulatoryLayer:
    def __init__(self, params: TwinParams, valve_position: float, pump_speed: float):
        pump = params.pump
        self.valve_loop = PIController(
            gain=0.10, integral_time_s=25.0, output_min=params.cdu_hx.min_valve_position, output_max=1.0,
            action="direct",
        )
        self.dp_loop = PIController(
            gain=0.05, integral_time_s=2.0, output_min=pump.min_speed, output_max=pump.max_speed
        )
        self.flow_loop = PIController(
            gain=0.0010, integral_time_s=1.5, output_min=pump.min_speed, output_max=pump.max_speed
        )
        self.valve_loop.reset(valve_position)
        self.dp_loop.reset(pump_speed)
        self.flow_loop.reset(pump_speed)
        self._active_pump_mode: PumpMode | None = None

    def update(self, measured: Measurements, setpoints: Setpoints, dt_s: float) -> Actuation:
        valve = self.valve_loop.update(setpoints.supply_c, measured.t_supply_c, dt_s)

        if setpoints.pump_mode != self._active_pump_mode:
            # bumpless transfer between Δp and flow control
            self.dp_loop.reset(measured.pump_speed)
            self.flow_loop.reset(measured.pump_speed)
            self._active_pump_mode = setpoints.pump_mode

        if setpoints.pump_mode == "dp":
            speed = self.dp_loop.update(setpoints.dp_bar, measured.dp_bar, dt_s)
        else:
            speed = self.flow_loop.update(setpoints.flow_lpm, measured.flow_lpm, dt_s)

        return Actuation(valve_position=valve, pump_speed=speed, plant_setpoint_c=setpoints.plant_supply_c)
