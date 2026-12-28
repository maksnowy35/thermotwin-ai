"""Deterministic copilot used when no LLM is configured (or the LLM call fails).

Keyword intent detection + regex slot filling + templated engineering reports. It calls the same
tools as the LLM path, so every number in its answers comes from a simulation, never from a template.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from ai.tools import ToolContext, ToolError, execute_tool, summarize_tool_result

INTENT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "annual": ("annual", "a year", "per year", "yearly", "whole year", "over a year", "booster", "heat pump",
               "roczn", "w roku", "przez rok", "pompa ciepła", "pompy ciepła", "pompą ciepła", "pompę ciepła",
               "pompa ciepla"),
    "counterfactual": ("what if", "what happens", "counterfactual", "simulate", "would happen", "co jeśli",
                       "co jesli", "co się stanie", "co sie stanie", "symul"),
    "diagnose": ("diagnos", "what's wrong", "what is wrong", "root cause", "why ", "fault", "anomal", "alarm",
                 "awari", "usterk", "dlaczego", "co jest nie tak"),
    "pareto": ("pareto", "trade-off", "tradeoff", "optimal flow", "best flow", "sweep", "design space", "kompromis"),
    "status": ("status", "telemetry", "right now", "current", "how is", "how are", "ppue", "margin", "stan ", "teraz"),
}
INTENT_PRIORITY = ("annual", "counterfactual", "diagnose", "pareto", "status")
BOOSTER_WORDS = ("booster", "heat pump", "70 °c", "70°c", "pompa ciepła", "pompy ciepła", "pompą ciepła",
                 "pompę ciepła", "pompie ciepła", "pompa ciepla")
TRAINING_WORDS = ("training", "trening", "uczeni")

PUMP_WORDS = ("pump", "impeller", "cavitation", "efficiency", "vfd", "pomp", "wirnik", "kawitac")
FOULING_WORDS = ("foul", "exchanger", " hx", "resistance", "scal", "zanieczy", "wymienni")
BLOCKAGE_WORDS = ("clog", "block", "cold plate", "cold-plate", "channel", "zatk", "zablok", "płyt", "plyt")
# whole words only: "tim" must not match "time"
TIM_PATTERN = re.compile(r"\b(?:tim|thermal (?:paste|interface)|interface material|pasta|interfejs\w*|ag(?:e)?ing|"
                         r"\w*starz\w*)\b")
AMBIENT_WORDS = ("ambient", "outside", "outdoor", "heatwave", "heat wave", "temperature", "otoczen", "upał", "upal")

PERCENT_PATTERN = re.compile(r"(\d+(?:[.,]\d+)?)\s*%")
KILOWATT_PATTERN = re.compile(r"(\d+(?:[.,]\d+)?)\s*kw\b", re.IGNORECASE)
CELSIUS_PATTERN = re.compile(r"(-?\d+(?:[.,]\d+)?)\s*°?\s*c\b", re.IGNORECASE)
NEARBY_CHARS = 60


@dataclass
class LocalReply:
    answer: str
    tool_calls: list[dict] = field(default_factory=list)


def classify_intent(message: str) -> str:
    text = f" {message.lower()} "
    for intent in INTENT_PRIORITY:
        if any(keyword in text for keyword in INTENT_KEYWORDS[intent]):
            return intent
    fault_words = PUMP_WORDS + FOULING_WORDS + BLOCKAGE_WORDS
    if PERCENT_PATTERN.search(text) and (any(word in text for word in fault_words) or TIM_PATTERN.search(text)):
        return "counterfactual"
    return "help"


def _number(raw: str) -> float:
    return float(raw.replace(",", "."))


def _distance_to(text: str, position: int, words: tuple[str, ...] | re.Pattern[str]) -> int:
    if isinstance(words, re.Pattern):
        matches = list(words.finditer(text))
    else:
        matches = [match for word in words for match in re.finditer(re.escape(word), text)]
    return min((abs(match.start() - position) for match in matches), default=10_000)


def extract_counterfactual_args(message: str) -> dict:
    text = message.lower()
    args: dict = {}

    # "resistance" belongs to the thermal interface when one is mentioned, otherwise to the HX
    fouling_words = tuple(w for w in FOULING_WORDS if w != "resistance") if TIM_PATTERN.search(text) else FOULING_WORDS
    for match in PERCENT_PATTERN.finditer(text):
        value = _number(match.group(1))
        distances = {
            "pump_efficiency_drop_pct": _distance_to(text, match.start(), PUMP_WORDS),
            "hx_fouling_pct": _distance_to(text, match.start(), fouling_words),
            "cold_plate_blockage_pct": _distance_to(text, match.start(), BLOCKAGE_WORDS),
            "tim_degradation_pct": _distance_to(text, match.start(), TIM_PATTERN),
        }
        key = min(distances, key=lambda name: distances[name])
        if distances[key] > NEARBY_CHARS:
            continue
        args.setdefault(key, value)

    loads = [_number(m.group(1)) for m in KILOWATT_PATTERN.finditer(text)]
    plausible_loads = [load for load in loads if 40.0 <= load <= 180.0]
    if plausible_loads:
        args["burst_level_kw"] = max(plausible_loads)

    for match in CELSIUS_PATTERN.finditer(text):
        if _distance_to(text, match.start(), AMBIENT_WORDS) <= NEARBY_CHARS:
            args["ambient_c"] = _number(match.group(1))
            break

    if any(word in text for word in ("heatwave", "heat wave", "upał", "upal", "fala upał")):
        args["heatwave"] = True
    if "pump_efficiency_drop_pct" not in args and any(word in text for word in ("cavitation", "impeller", "kawitac")):
        args["pump_efficiency_drop_pct"] = 25.0
    if "hx_fouling_pct" not in args and any(word in text for word in ("foul", "zanieczy")):
        args["hx_fouling_pct"] = 40.0
    if "cold_plate_blockage_pct" not in args and any(word in text for word in ("clog", "block", "zatk", "zablok")):
        args["cold_plate_blockage_pct"] = 50.0
    if "tim_degradation_pct" not in args and TIM_PATTERN.search(text):
        args["tim_degradation_pct"] = 40.0
    return args


def _call(context: ToolContext, name: str, args: dict, trace: list[dict]) -> dict:
    result, duration_ms = execute_tool(name, args, context)
    trace.append({
        "name": name,
        "arguments": args,
        "summary": summarize_tool_result(name, result),
        "result": result,
        "duration_ms": round(duration_ms, 1),
    })
    return result


def _delta(faulted: float, nominal: float | None, unit: str, digits: int = 1) -> str:
    if nominal is None:
        return ""
    delta = faulted - nominal
    if abs(delta) < 0.5 * 10**-digits:
        return " (same as healthy)"
    return f" ({delta:+.{digits}f} {unit} vs healthy)"


def _render_counterfactual(result: dict) -> str:
    spec = result["spec"]
    faults = []
    if spec["pump_efficiency_drop_pct"]:
        faults.append(f"pump efficiency −{spec['pump_efficiency_drop_pct']:.0f} %")
    if spec["hx_fouling_pct"]:
        faults.append(f"HX fouling +{spec['hx_fouling_pct']:.0f} % resistance")
    if spec["cold_plate_blockage_pct"]:
        faults.append(f"{spec['cold_plate_blockage_pct']:.0f} % of one tray's cold-plate channels blocked")
    if spec["tim_degradation_pct"]:
        faults.append(f"thermal interface aged (+{spec['tim_degradation_pct']:.0f} % die-to-plate resistance)")
    if spec["heatwave"]:
        faults.append("heatwave to 38 °C")
    title = ", ".join(faults) or "no faults"
    lines = [
        f"### Counterfactual — {title} during a {spec['burst_level_kw']:.0f} kW burst",
        f"Closed-loop RK45 simulation, {spec['duration_s']:.0f} s, burst at t = {spec['burst_at_s']:.0f} s, "
        f"ambient {spec['ambient_c']:.0f} °C.",
        "",
        "| Metric | Baseline PID | AI MPC |",
        "|---|---|---|",
    ]
    runs = {name: data["faulted"] for name, data in result["results"].items()}
    nominal = {name: data["nominal"] for name, data in result["results"].items()}

    def row(label: str, render: Callable[[dict, dict | None], str]) -> str:
        cells = [render(runs[name], nominal[name]) for name in ("baseline", "mpc") if name in runs]
        return f"| {label} | " + " | ".join(cells) + " |"

    lines.append(row("Peak junction", lambda r, n: f"{r['peak_t_chip_c']:.1f} °C"
                     + _delta(r["peak_t_chip_c"], n["peak_t_chip_c"] if n else None, "K")))
    lines.append(row("Min margin to throttling", lambda r, n: f"{r['min_margin_k']:.1f} K"))
    if spec["cold_plate_blockage_pct"]:
        lines.append(row("Worst hot spot", lambda r, n: f"{r['peak_hotspot_k']:.1f} K above median (tray {r['hottest_tray']})"))
    if spec["tim_degradation_pct"]:
        lines.append(row("Model error, physics → learned", lambda r, n: (
            f"{r['learning']['rmse_physics_k']:.1f} → {r['learning']['rmse_hybrid_k']:.1f} K"
            + (" (applied)" if r["learning"]["trusted"] else " (still learning)")) if r.get("learning") else "no model"))
    lines.append(row("Throttling", lambda r, n: f"{r['throttle_s']:.0f} s" if r["throttle_s"] else "none"))
    lines.append(row("Avg cooling power", lambda r, n: f"{r['average_cooling_kw']:.2f} kW"
                     + _delta(r["average_cooling_kw"], n["average_cooling_kw"] if n else None, "kW", 2)))
    lines.append(row("Avg pPUE", lambda r, n: f"{r['average_ppue']:.4f}"))
    lines.append(row("Final flow", lambda r, n: f"{r['final_flow_lpm']:.0f} L/min @ {r['final_pump_speed'] * 100:.0f} % speed"))
    lines.append(row("Spray water", lambda r, n: f"{r['water_l']:.1f} L"))

    findings = []
    for name, run in runs.items():
        label = "Baseline" if name == "baseline" else "MPC"
        if run["throttle_s"] > 0:
            findings.append(f"- **{label} throttles** for {run['throttle_s']:.0f} s and loses "
                            f"{run['lost_compute_kwh']:.2f} kWh of GPU work.")
        if run["worst_flow_delivery_pct"] < 95.0:
            findings.append(f"- {label}: the pump delivered only {run['worst_flow_delivery_pct']:.0f} % of the requested "
                            "flow at some point — the VFD ran out of speed.")
        healthy = nominal[name]
        if healthy and spec["pump_efficiency_drop_pct"]:
            flow_loss = 1.0 - run["final_flow_lpm"] / max(healthy["final_flow_lpm"], 1.0)
            findings.append(f"- {label}: final flow {flow_loss * 100:.0f} % lower than with a healthy pump "
                            f"(FDD estimates pump health at {run['pump_health_estimate']:.2f}).")
    if "baseline" in runs and "mpc" in runs:
        saving = 1.0 - runs["mpc"]["average_cooling_kw"] / max(runs["baseline"]["average_cooling_kw"], 1e-6)
        margin = runs["mpc"]["min_margin_k"]
        if saving >= 0.0:
            findings.append(f"- MPC needs {saving * 100:.0f} % less cooling power than the baseline in this scenario while "
                            f"keeping ≥ {margin:.1f} K margin.")
        else:
            findings.append(f"- MPC needs {-saving * 100:.0f} % more cooling power than the baseline here: it runs closer "
                            f"to the limit, so it pays to win back the margin the faults took (≥ {margin:.1f} K kept).")
    if not any(run["throttle_s"] > 0 for run in runs.values()):
        findings.append("- Neither controller reaches the 85 °C throttle point.")

    lines += ["", "**Findings**", *findings, "", "**Recommended actions**"]
    if spec["pump_efficiency_drop_pct"]:
        lines.append("- Inspect suction pressure / NPSH and the impeller; keep the standby pump ready for full load.")
    if spec["hx_fouling_pct"]:
        lines.append("- Schedule an HX clean; until then run colder facility water to restore the CDU approach.")
    if spec["cold_plate_blockage_pct"]:
        lines.append("- Pull the affected tray at the next maintenance window: flush the cold plates, check the quick "
                     "disconnects and the CDU strainer. Plan cooling for the hot tray, not the rack average.")
    if spec["tim_degradation_pct"]:
        lines.append("- Junctions run hotter than the model expects at every load: trend the junction-to-supply rise "
                     "per kW and plan a thermal-interface rework; until then the MPC must learn or bias the error.")
    if spec["heatwave"]:
        lines.append("- Run the TCS loop warmer during the heatwave so the dry cooler can reject heat without spray.")
    if not (spec["pump_efficiency_drop_pct"] or spec["hx_fouling_pct"] or spec["cold_plate_blockage_pct"]
            or spec["tim_degradation_pct"] or spec["heatwave"]):
        lines.append("- None required; the scenario is within design limits.")
    return "\n".join(lines)


def _render_diagnosis(result: dict) -> str:
    lines = [f"### Fault diagnosis at t = {result['sim_time_s']:.0f} s",
             f"Ambient {result['environment']['t_db_c']:.1f} °C, IT demand {result['environment']['it_demand_kw']:.0f} kW."]
    for controller, findings in result["diagnosis"].items():
        label = "Baseline PID" if controller == "baseline" else "AI MPC"
        lines += ["", f"**{label}**"]
        for finding in findings:
            lines.append(f"- `{finding['fault']}` (confidence {finding['confidence']:.0%}): {finding['evidence']} "
                         f"→ {finding['action']}")
    injected = result["injected_scenario"]
    blocked = injected.get("blocked_cold_plate")
    blockage = f"tray {blocked['tray']} {blocked['blocked_pct']:.0f} % blocked" if blocked else "none"
    lines += ["", f"_Ground truth injected in the twin: HX fouling {injected['hx_fouling'] * 100:.0f} %, "
                  f"pump health {injected['pump_health'] * 100:.0f} %, cold-plate blockage {blockage}, "
                  f"heatwave {injected['heatwave']}._"]
    return "\n".join(lines)


def _render_status(result: dict) -> str:
    base, mpc = result["controllers"]["baseline"], result["controllers"]["mpc"]
    env = result["environment"]
    lines = [
        f"### Live status at t = {result['sim_time_s']:.0f} s",
        f"IT demand {env['it_demand_kw']:.0f} kW, ambient {env['t_db_c']:.1f} °C (wet-bulb {env['t_wb_c']:.1f} °C).",
        "",
        "| | Baseline PID | AI MPC |",
        "|---|---|---|",
        f"| Hottest junction / margin | {base['t_chip']:.1f} °C / {base['margin_k']:.1f} K | {mpc['t_chip']:.1f} °C / {mpc['margin_k']:.1f} K |",
        f"| Hottest tray / spread | tray {base['hottest_tray']}, +{base['hotspot_k']:.1f} K / {base['flow_spread_pct']:.1f} % | "
        f"tray {mpc['hottest_tray']}, +{mpc['hotspot_k']:.1f} K / {mpc['flow_spread_pct']:.1f} % |",
        f"| Supply / return | {base['t_supply']:.1f} / {base['t_return']:.1f} °C | {mpc['t_supply']:.1f} / {mpc['t_return']:.1f} °C |",
        f"| Flow / Δp | {base['flow_lpm']:.0f} L/min / {base['dp_bar']:.2f} bar | {mpc['flow_lpm']:.0f} L/min / {mpc['dp_bar']:.2f} bar |",
        f"| Cooling power | {base['cooling_kw']:.2f} kW | {mpc['cooling_kw']:.2f} kW |",
        f"| pPUE / WUE | {base['ppue']:.4f} / {base['wue']:.2f} | {mpc['ppue']:.4f} / {mpc['wue']:.2f} |",
        f"| Heat to district heating | {base['dh_kw']:.1f} kW | {mpc['dh_kw']:.1f} kW |",
        f"| Net cost | ${base['cost_per_h']:.2f}/h | ${mpc['cost_per_h']:.2f}/h |",
        "",
        f"Session so far: MPC saved {result['session_totals']['cooling_energy_saving_pct']:.0f} % of cooling energy "
        f"(${result['session_totals']['cost_saving']:.2f}).",
    ]
    return "\n".join(lines)


def extract_annual_args(message: str) -> dict:
    text = message.lower()
    args: dict = {"dh_mode": "booster" if any(word in text for word in BOOSTER_WORDS) else "direct"}
    for match in PERCENT_PATTERN.finditer(text):
        if _distance_to(text, match.start(), TRAINING_WORDS) <= NEARBY_CHARS:
            args["training_share_pct"] = _number(match.group(1))
            break
    return args


def _render_annual(result: dict) -> str:
    base, mpc = result["baseline"]["totals"], result["mpc"]["totals"]
    booster = result["spec"]["dh_mode"] == "booster"
    network = "booster heat pump into a 70 °C network" if booster else "direct exchanger into a low-temperature network"
    rows = [
        ("Cooling electricity", "cooling_mwh", "MWh", 1),
        ("Annual pPUE", "ppue", "", 3),
        ("Heat sold", "heat_sold_mwh", "MWh", 0),
        *([("Heat-pump electricity", "heat_pump_mwh", "MWh", 0)] if booster else []),
        ("ERE", "ere", "", 3),
        ("Spray water", "water_m3", "m³", 1),
        ("Net energy cost", "cost_k", "k$", 1),
        ("CO2", "co2_t", "t", 0),
        ("Lowest margin to throttling", "min_margin_k", "K", 1),
    ]
    lines = [
        f"### Typical Warsaw year — {network}",
        f"{result['training_hours']} h of 150 kW training, the rest 85 kW inference; ambient "
        f"{result['climate']['min_c']:.0f} to {result['climate']['max_c']:.0f} °C.",
        "",
        "| | Baseline PID | AI MPC (steady optimum) |",
        "|---|---|---|",
    ]
    lines += [f"| {label} | {base[key]:.{digits}f} {unit} | {mpc[key]:.{digits}f} {unit} |"
              for label, key, unit, digits in rows]
    summary = result["summary"]
    lines += [
        "",
        f"The MPC's operating points use **{summary['cooling_energy_saving_pct']:.0f} % less cooling electricity** "
        f"and save {summary['cost_saving_k']:.1f} k$ and {summary['co2_saving_t']:.0f} t CO2 a year.",
        "",
        "_Hour-by-hour steady state over a typical year built from 1991–2020 monthly normals; transients are not "
        "included._",
    ]
    return "\n".join(lines)


def _render_pareto(result: dict) -> str:
    knee = result["knee"]
    if knee is None:
        return "No design in the sweep keeps the junction below the throttle limit."
    lines = [
        f"### Pareto sweep — {result['n_points']} designs ({result['feasible_points']} feasible), "
        f"{result['compute_s'] * 1000:.0f} ms",
        f"Knee of the front: **{knee['flow_lpm']:.0f} L/min, cold-plate R ×{knee['r_scale']}, supply {knee['supply_c']:.0f} °C** "
        f"→ peak junction {knee['peak_t_chip_c']:.1f} °C at {knee['cooling_kw']:.2f} kW total cooling.",
        "",
        "| Flow | R scale | Supply | Peak junction | Cooling | Δp |",
        "|---|---|---|---|---|---|",
    ]
    lines += [f"| {p['flow_lpm']:.0f} L/min | ×{p['r_scale']} | {p['supply_c']:.0f} °C | {p['peak_t_chip_c']:.1f} °C | "
              f"{p['cooling_kw']:.2f} kW | {p['dp_bar']:.2f} bar |" for p in result["frontier"][:8]]
    return "\n".join(lines)


HELP_TEXT = """I am the ThermoTwin copilot (offline deterministic mode — no LLM key configured). I can:

- **Run counterfactuals** — *"What happens if pump efficiency drops by 30 % during a 150 kW burst?"* or
  *"What if 60 % of one tray's cold-plate channels clog?"*
- **Diagnose faults** — *"Diagnose the current anomalies"*
- **Summarise live telemetry** — *"What is the status right now?"*
- **Explore the design space** — *"Show me the Pareto trade-off between flow and cooling power"*
- **Look at a whole year** — *"What would a booster heat pump earn over a year?"*

Every number I report comes from a fresh simulation or the live twin."""


def answer(message: str, context: ToolContext) -> LocalReply:
    intent = classify_intent(message)
    trace: list[dict] = []
    try:
        if intent == "annual":
            result = _call(context, "run_annual_report", extract_annual_args(message), trace)
            return LocalReply(_render_annual(result), trace)
        if intent == "counterfactual":
            result = _call(context, "run_counterfactual", extract_counterfactual_args(message), trace)
            return LocalReply(_render_counterfactual(result), trace)
        if intent == "diagnose":
            return LocalReply(_render_diagnosis(_call(context, "diagnose_faults", {}, trace)), trace)
        if intent == "pareto":
            return LocalReply(_render_pareto(_call(context, "run_pareto_sweep", {}, trace)), trace)
        if intent == "status":
            return LocalReply(_render_status(_call(context, "get_live_telemetry", {}, trace)), trace)
    except ToolError as error:
        return LocalReply(f"I could not run that: {error}.", trace)
    return LocalReply(HELP_TEXT, trace)
