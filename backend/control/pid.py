from dataclasses import dataclass, field
from typing import Literal

Action = Literal["direct", "reverse"]


@dataclass
class PIController:
    """Discrete PI controller with conditional-integration anti-windup.

    `direct` action raises the output when the measurement is above setpoint (cooling valve);
    `reverse` raises it when the measurement is below setpoint (pump speed on a Δp or flow loop).
    """

    gain: float
    integral_time_s: float
    output_min: float
    output_max: float
    action: Action = "reverse"
    integral: float = field(default=0.0, init=False)

    def reset(self, output: float) -> None:
        """Bumpless start: the next update returns `output` if the error is zero."""
        self.integral = min(max(output, self.output_min), self.output_max)

    def update(self, setpoint: float, measurement: float, dt_s: float) -> float:
        error = measurement - setpoint if self.action == "direct" else setpoint - measurement
        candidate_integral = self.integral + self.gain * dt_s / self.integral_time_s * error
        unclamped = self.gain * error + candidate_integral
        output = min(max(unclamped, self.output_min), self.output_max)

        pushing_past_max = unclamped > self.output_max and error > 0.0
        pushing_past_min = unclamped < self.output_min and error < 0.0
        if not (pushing_past_max or pushing_past_min):
            self.integral = min(max(candidate_integral, self.output_min), self.output_max)
        return output
