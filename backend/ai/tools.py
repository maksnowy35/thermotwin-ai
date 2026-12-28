"""Tools the copilot can call. Every number they return comes from the live twin or a fresh simulation."""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

from sim.annual import AnnualSpec, run_annual
from sim.counterfactual import CounterfactualSpec, run_counterfactual
from sim.pareto import SweepSpec, run_pareto_sweep
from sim.twin import TwinSession

logger = logging.getLogger(__name__)


class ToolError(Exception):
    pass


@dataclass
class ToolContext:
    twin: TwinSession | None


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict
    handler: Callable[[ToolContext, dict], dict]


TELEMETRY_KEYS = (
    "t_chip", "t_chip_mean", "margin_k", "hottest_tray", "hotspot_k", "flow_spread_pct", "t_supply", "t_supply_sp",
    "t_return", "t_facility", "flow_lpm", "dp_bar", "pump_speed", "valve", "it_kw", "throttle", "cooling_kw", "ppue",
    "wue", "ere", "dh_kw", "dh_mode", "heat_pump_kw", "heat_pump_cop", "chiller_kw", "fan_kw", "pump_kw",
    "cost_per_h", "fouling_est", "pump_health_est",
    "hotspot_ratio_est", "adiabatic", "chiller_saturated",
)


def _require_twin(context: ToolContext) -> TwinSession:
    if context.twin is None:
        raise ToolError("no live twin session is attached to this conversation")
    return context.twin


def _clamp(value: object, low: float, high: float, default: float) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return min(max(number, low), high)


def get_live_telemetry(context: ToolContext, _args: dict) -> dict:
    twin = _require_twin(context)
    frame = twin.snapshot()
    summary = twin.summary()
    return {
        "sim_time_s": frame["t_s"],
        "environment": frame["env"],
        "scenario": frame["scenario"],
        "controllers": {
            name: {key: telemetry[key] for key in TELEMETRY_KEYS} | {"setpoints": telemetry["supervisor"]}
            for name, telemetry in frame["plants"].items()
        },
        "session_totals": {
            "baseline_cooling_kwh": summary["baseline"]["cooling_kwh"],
            "mpc_cooling_kwh": summary["mpc"]["cooling_kwh"],
            "cooling_energy_saving_pct": summary["cooling_energy_saving_pct"],
            "cost_saving": summary["cost_saving"],
        },
        "recent_anomalies": list(twin.anomalies)[-8:],
    }


def run_counterfactual_tool(context: ToolContext, args: dict) -> dict:
    base_load_kw, ambient_c, rh_pct = 85.0, 22.0, 50.0
    if context.twin is not None:
        scenario = context.twin.scenario
        base_load_kw = scenario.base_load_w / 1e3
        ambient_c, rh_pct = scenario.nominal_ambient_c, scenario.nominal_rh_pct
    spec = CounterfactualSpec(
        burst_level_kw=_clamp(args.get("burst_level_kw"), 40.0, 180.0, 150.0),
        base_load_kw=min(base_load_kw, 150.0),
        pump_efficiency_drop_pct=_clamp(args.get("pump_efficiency_drop_pct"), 0.0, 60.0, 0.0),
        hx_fouling_pct=_clamp(args.get("hx_fouling_pct"), 0.0, 150.0, 0.0),
        cold_plate_blockage_pct=_clamp(args.get("cold_plate_blockage_pct"), 0.0, 80.0, 0.0),
        tim_degradation_pct=_clamp(args.get("tim_degradation_pct"), 0.0, 150.0, 0.0),
        ambient_c=_clamp(args.get("ambient_c"), -20.0, 45.0, ambient_c),
        rh_pct=rh_pct,
        heatwave=bool(args.get("heatwave", False)),
        duration_s=_clamp(args.get("duration_s"), 180.0, 900.0, 600.0),
    )
    return run_counterfactual(spec)


def _diagnose_controller(telemetry: dict) -> list[dict]:
    findings = []
    approach = telemetry["t_supply"] - telemetry["t_facility"]
    fouling = telemetry["fouling_est"]
    if fouling > 0.12:
        findings.append({
            "fault": "cdu_hx_fouling",
            "confidence": round(min(1.0, fouling / 0.4), 2),
            "evidence": (f"Measured CDU UA is {fouling * 100:.0f} % below the clean-model UA at the same flows; "
                         f"approach {approach:.1f} K with the valve {telemetry['valve'] * 100:.0f} % open."),
            "action": "Plan a backflush / chemical clean of the plate HX; meanwhile run colder facility water "
                      "(the MPC does this automatically by resetting the plant approach).",
        })
    health = telemetry["pump_health_est"]
    if health < 0.92:
        findings.append({
            "fault": "pump_impeller_degradation",
            "confidence": round(min(1.0, (1.0 - health) / 0.25), 2),
            "evidence": (f"Pump develops {health * 100:.0f} % of its catalogue head at {telemetry['pump_speed'] * 100:.0f} % "
                         f"speed and {telemetry['flow_lpm']:.0f} L/min."),
            "action": "Check suction pressure / NPSH margin for cavitation, inspect the impeller, switch to the standby "
                      "pump if the rack goes back to full load.",
        })
    if telemetry["hotspot_k"] > 4.0:
        tray = telemetry["hottest_tray"]
        flows = telemetry["tray_flow_lpm"]
        tray_flow, mean_flow = flows[tray - 1], sum(flows) / len(flows)
        findings.append({
            "fault": "cold_plate_flow_restriction",
            "confidence": round(min(1.0, telemetry["hotspot_k"] / 10.0), 2),
            "evidence": (f"Tray {tray} junction {telemetry['hotspot_k']:.1f} K above the rack median at equal power; "
                         f"tray outlet {telemetry['tray_t_out'][tray - 1]:.1f} °C vs return {telemetry['t_return']:.1f} °C, "
                         f"modelled tray flow {tray_flow:.1f} L/min vs {mean_flow:.1f} L/min average."),
            "action": f"Inspect tray {tray}'s quick disconnects and cold-plate filter / micro-channels; check the CDU "
                      "strainer. Until then the MPC plans for the hot tray (hot-spot factor "
                      f"{telemetry['hotspot_ratio_est']:.2f}).",
        })
    learning = (telemetry.get("plan") or {}).get("learning") or {}
    if learning.get("rmse_physics_k", 0.0) > 1.5 and learning.get("samples", 0) >= 80:
        correction = telemetry["plan"]["learned_correction_k"]
        findings.append({
            "fault": "model_mismatch",
            "confidence": round(min(1.0, learning["rmse_physics_k"] / 5.0), 2),
            "evidence": (f"The MPC's physics model misses the hottest junction by {learning['rmse_physics_k']:.1f} K RMS over "
                         f"the last {min(learning['samples'], 400)} checks; its learned correction brings that to "
                         f"{learning['rmse_hybrid_k']:.1f} K and currently adds {correction:+.1f} K. The error grows with "
                         f"power (learned load weight {learning['weights']['load']:.1f} K), which points at the "
                         "thermal path: aged thermal interface material or a cold-plate contact problem."),
            "action": "Trend junction-to-supply rise per kW over weeks and schedule a thermal-interface rework; keep the "
                      "learned correction on until then." if learning.get("applied") else
                      "Turn the MPC's learned correction on, or raise its margin, until the thermal path is fixed.",
        })
    supply_error = telemetry["t_supply"] - telemetry["t_supply_sp"]
    if telemetry["chiller_saturated"] or supply_error > 1.0:
        findings.append({
            "fault": "heat_rejection_capacity_limit",
            "confidence": 0.8 if telemetry["chiller_saturated"] else 0.6,
            "evidence": f"TCS supply {supply_error:+.1f} K off setpoint; chiller saturated: {telemetry['chiller_saturated']}.",
            "action": "Raise the supply setpoint while margin allows, enable adiabatic assist, or defer the burst.",
        })
    if telemetry["throttle"] < 0.999:
        findings.append({
            "fault": "gpu_thermal_throttling",
            "confidence": 1.0,
            "evidence": f"GPUs at {telemetry['throttle'] * 100:.0f} % power, junction {telemetry['t_chip']:.1f} °C.",
            "action": "Increase flow / lower supply temperature immediately; check pump and HX health.",
        })
    elif telemetry["margin_k"] < 5.0:
        findings.append({
            "fault": "low_thermal_margin",
            "confidence": 0.7,
            "evidence": f"Junction {telemetry['t_chip']:.1f} °C, {telemetry['margin_k']:.1f} K below the throttle limit.",
            "action": "Watch the next load step; give the MPC more headroom (min margin) if this persists.",
        })
    if telemetry["adiabatic"]:
        findings.append({
            "fault": "adiabatic_water_use",
            "confidence": 0.5,
            "evidence": f"Spray pads active, WUE {telemetry['wue']:.2f} L/kWh.",
            "action": "Warmer coolant lets the dry cooler run dry; consider a higher supply setpoint.",
        })
    if not findings:
        findings.append({
            "fault": "none",
            "confidence": 0.9,
            "evidence": "HX UA, pump curve, supply tracking and thermal margin are all within normal bands.",
            "action": "No action needed.",
        })
    return sorted(findings, key=lambda finding: finding["confidence"], reverse=True)


def diagnose_faults(context: ToolContext, _args: dict) -> dict:
    twin = _require_twin(context)
    frame = twin.snapshot()
    return {
        "sim_time_s": frame["t_s"],
        "environment": frame["env"],
        "injected_scenario": frame["scenario"],
        "diagnosis": {name: _diagnose_controller(telemetry) for name, telemetry in frame["plants"].items()},
        "active_anomalies": [event for event in list(twin.anomalies)[-20:] if event["state"] == "raised"],
    }


def run_annual_tool(context: ToolContext, args: dict) -> dict:
    mode = "booster" if args.get("dh_mode") == "booster" else "direct"
    share = _clamp(args.get("training_share_pct"), 0.0, 90.0, 40.0)
    return run_annual(AnnualSpec(dh_mode=mode, training_share=round(share, 1) / 100.0))


def run_pareto_tool(context: ToolContext, args: dict) -> dict:
    supply = args.get("supply_temps_c")
    spec = SweepSpec(
        supply_temps_c=tuple(_clamp(t, 25.0, 45.0, 34.0) for t in supply[:6]) if supply else SweepSpec.supply_temps_c,
        ambient_c=_clamp(args.get("ambient_c"), -20.0, 45.0, 22.0),
    )
    result = run_pareto_sweep(spec)
    points = result["points"]
    return {
        "n_points": result["n_points"],
        "feasible_points": sum(point["feasible"] for point in points),
        "knee": points[result["knee"]] if result["knee"] is not None else None,
        "frontier": [points[index] for index in result["frontier"]][:14],
        "t_limit_c": result["t_limit_c"],
        "compute_s": result["compute_s"],
    }


TOOLS = (
    ToolSpec(
        "get_live_telemetry",
        "Current state of the live twin for both controllers (baseline PID and MPC): temperatures, flow, "
        "pressure, cooling power, pPUE, WUE, thermal margin, cost, fault estimates and recent anomalies.",
        {"type": "object", "properties": {}, "additionalProperties": False},
        get_live_telemetry,
    ),
    ToolSpec(
        "run_counterfactual",
        "Run a closed-loop what-if simulation (both controllers, with and without the faults) of a training "
        "burst from the current base load. Use for questions like 'what happens if pump efficiency drops by 30 % "
        "during a 150 kW burst'.",
        {
            "type": "object",
            "properties": {
                "burst_level_kw": {"type": "number", "minimum": 40, "maximum": 180,
                                   "description": "IT load during the burst, kW (rack nameplate 150 kW)."},
                "pump_efficiency_drop_pct": {"type": "number", "minimum": 0, "maximum": 60,
                                             "description": "Impeller wear / cavitation: % loss of pump head and efficiency."},
                "hx_fouling_pct": {"type": "number", "minimum": 0, "maximum": 150,
                                   "description": "Extra CDU heat-exchanger thermal resistance from fouling, %."},
                "cold_plate_blockage_pct": {"type": "number", "minimum": 0, "maximum": 80,
                                            "description": "Share of the cold-plate micro-channels blocked on one "
                                                           "tray (debris / corrosion), %."},
                "tim_degradation_pct": {"type": "number", "minimum": 0, "maximum": 150,
                                        "description": "Aged thermal interface (paste pump-out / dry-out) on every "
                                                       "package: extra die-to-cold-plate resistance, %."},
                "ambient_c": {"type": "number", "minimum": -20, "maximum": 45, "description": "Dry-bulb ambient, °C."},
                "heatwave": {"type": "boolean", "description": "Ramp ambient to 38 °C / 35 % RH at the start."},
                "duration_s": {"type": "number", "minimum": 180, "maximum": 900, "description": "Simulated seconds."},
            },
            "additionalProperties": False,
        },
        run_counterfactual_tool,
    ),
    ToolSpec(
        "diagnose_faults",
        "Residual-based fault diagnosis of the live twin (HX fouling from measured vs clean UA, pump wear from the "
        "pump curve, per-tray hot spots, model mismatch learned by the MPC, plant capacity, thermal margin, water "
        "use) with ranked hypotheses and recommended actions.",
        {"type": "object", "properties": {}, "additionalProperties": False},
        diagnose_faults,
    ),
    ToolSpec(
        "run_pareto_sweep",
        "Vectorised design sweep over flow rate x cold-plate thermal resistance x supply temperature through a "
        "150 kW burst. Returns the Pareto front of peak junction temperature vs total cooling power and its knee.",
        {
            "type": "object",
            "properties": {
                "supply_temps_c": {"type": "array", "items": {"type": "number"}, "maxItems": 6},
                "ambient_c": {"type": "number", "minimum": -20, "maximum": 45},
            },
            "additionalProperties": False,
        },
        run_pareto_tool,
    ),
    ToolSpec(
        "run_annual_report",
        "Hour-by-hour steady-state evaluation of a typical Warsaw year (1991-2020 normals) for the baseline and "
        "the MPC's steady optimum: annual cooling energy, pPUE, WUE, ERE, heat sold, heat-pump electricity, cost "
        "and CO2, by month. Use for yearly questions and to compare the direct district-heating exchanger with "
        "the booster heat pump.",
        {
            "type": "object",
            "properties": {
                "dh_mode": {"type": "string", "enum": ["direct", "booster"],
                            "description": "direct: low-temperature network; booster: heat pump into a 70 °C network."},
                "training_share_pct": {"type": "number", "minimum": 0, "maximum": 90,
                                       "description": "Share of the hours with a 150 kW training job."},
            },
            "additionalProperties": False,
        },
        run_annual_tool,
    ),
)
TOOLS_BY_NAME = {tool.name: tool for tool in TOOLS}


def execute_tool(name: str, args: dict | None, context: ToolContext) -> tuple[dict, float]:
    tool = TOOLS_BY_NAME.get(name)
    if tool is None:
        raise ToolError(f"unknown tool: {name}")
    started = time.perf_counter()
    result = tool.handler(context, args or {})
    duration_ms = (time.perf_counter() - started) * 1000.0
    logger.info("tool %s(%s) took %.0f ms", name, args, duration_ms)
    return result, duration_ms


def compact_for_llm(name: str, result: dict) -> dict:
    """Strip the time series the UI plots; the model only needs the scalar results."""
    if name == "run_annual_report":
        return {
            "spec": result["spec"],
            "summary": result["summary"],
            "baseline": {key: result["baseline"][key] for key in ("totals", "monthly")},
            "mpc": {key: result["mpc"][key] for key in ("totals", "monthly")},
            "climate": {key: result["climate"][key] for key in ("monthly_mean_c", "min_c", "max_c")},
        }
    if name != "run_counterfactual":
        return result
    compact = {"spec": result["spec"], "results": {}}
    for controller, runs in result["results"].items():
        compact["results"][controller] = {
            label: {key: value for key, value in run.items() if key != "series"} if run else None
            for label, run in runs.items()
        }
    return compact


def summarize_tool_result(name: str, result: dict) -> str:
    if name == "run_counterfactual":
        parts = []
        for controller, runs in result["results"].items():
            run = runs["faulted"]
            parts.append(f"{controller}: peak {run['peak_t_chip_c']:.1f} °C, {run['average_cooling_kw']:.2f} kW")
        return "; ".join(parts) + f" ({result['compute_s']:.1f} s compute)"
    if name == "diagnose_faults":
        top = {controller: findings[0]["fault"] for controller, findings in result["diagnosis"].items()}
        return ", ".join(f"{controller}: {fault}" for controller, fault in top.items())
    if name == "run_pareto_sweep":
        knee = result["knee"]
        if knee is None:
            return "no feasible design"
        return (f"{result['n_points']} designs; knee at {knee['flow_lpm']:.0f} L/min, R×{knee['r_scale']}, "
                f"{knee['supply_c']:.0f} °C → {knee['peak_t_chip_c']:.1f} °C / {knee['cooling_kw']:.2f} kW")
    if name == "run_annual_report":
        totals = result["mpc"]["totals"]
        return (f"{result['spec']['dh_mode']}: MPC {totals['cooling_mwh']:.1f} MWh cooling, "
                f"{result['summary']['cooling_energy_saving_pct']:.0f} % below baseline")
    if name == "get_live_telemetry":
        mpc = result["controllers"]["mpc"]
        base = result["controllers"]["baseline"]
        return f"t={result['sim_time_s']:.0f} s; pPUE baseline {base['ppue']:.3f} vs MPC {mpc['ppue']:.3f}"
    return "done"
