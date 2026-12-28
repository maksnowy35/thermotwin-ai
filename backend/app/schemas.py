from typing import Literal

from pydantic import BaseModel, Field, field_validator

SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{8,64}$"

Action = Literal[
    "burst", "end_burst", "heatwave", "end_heatwave", "fouling", "pump_degradation", "cold_plate_blockage",
    "tim_aging", "clear_faults", "clear_all",
]


class ActionRequest(BaseModel):
    action: Action
    value: float | None = Field(None, ge=0.0, le=200.0)


class SettingsRequest(BaseModel):
    base_load_kw: float | None = Field(None, ge=20.0, le=150.0)
    ambient_c: float | None = Field(None, ge=-20.0, le=45.0)
    rh_pct: float | None = Field(None, ge=5.0, le=99.0)
    speed: float | None = Field(None, ge=1.0, le=60.0)
    manifold: Literal["U", "Z"] | None = None
    mpc_learning: bool | None = None
    dh_mode: Literal["direct", "booster"] | None = None


def _check_range(values: list[float] | None, low: float, high: float, name: str) -> list[float] | None:
    if values is not None and any(not low <= value <= high for value in values):
        raise ValueError(f"{name} must lie between {low} and {high}")
    return values


class SweepRequest(BaseModel):
    flows_lpm: list[float] | None = Field(None, min_length=2, max_length=20)
    r_scales: list[float] | None = Field(None, min_length=1, max_length=12)
    supply_temps_c: list[float] | None = Field(None, min_length=1, max_length=6)
    base_load_kw: float = Field(85.0, ge=20.0, le=150.0)
    burst_kw: float = Field(150.0, ge=40.0, le=180.0)
    ambient_c: float = Field(22.0, ge=-20.0, le=45.0)
    rh_pct: float = Field(50.0, ge=5.0, le=99.0)

    @field_validator("flows_lpm")
    @classmethod
    def _flows(cls, values: list[float] | None) -> list[float] | None:
        return _check_range(values, 60.0, 360.0, "flows_lpm")

    @field_validator("r_scales")
    @classmethod
    def _r_scales(cls, values: list[float] | None) -> list[float] | None:
        return _check_range(values, 0.4, 2.0, "r_scales")

    @field_validator("supply_temps_c")
    @classmethod
    def _supply(cls, values: list[float] | None) -> list[float] | None:
        return _check_range(values, 25.0, 45.0, "supply_temps_c")


class AnnualRequest(BaseModel):
    dh_mode: Literal["direct", "booster"] = "direct"
    training_share_pct: float = Field(40.0, ge=0.0, le=90.0)


class CounterfactualRequest(BaseModel):
    burst_level_kw: float = Field(150.0, ge=40.0, le=180.0)
    base_load_kw: float = Field(85.0, ge=20.0, le=150.0)
    pump_efficiency_drop_pct: float = Field(0.0, ge=0.0, le=60.0)
    hx_fouling_pct: float = Field(0.0, ge=0.0, le=150.0)
    cold_plate_blockage_pct: float = Field(0.0, ge=0.0, le=80.0)
    tim_degradation_pct: float = Field(0.0, ge=0.0, le=150.0)
    ambient_c: float = Field(22.0, ge=-20.0, le=45.0)
    heatwave: bool = False
    duration_s: float = Field(600.0, ge=180.0, le=900.0)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class CopilotRequest(BaseModel):
    session_id: str | None = Field(None, pattern=SESSION_ID_PATTERN)
    message: str = Field(min_length=1, max_length=2000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=12)
