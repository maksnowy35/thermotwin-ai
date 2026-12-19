"""Reproducible PID-vs-MPC benchmark and energy-conservation check.

Runs the canned 30-minute scenario used in the README and prints a markdown table:
  0-5 min   85 kW, 22 °C                (steady inference load)
  5-20 min  150 kW training burst       (announced 60 s ahead by the scheduler)
  15 min    heatwave ramps to 38 °C     (over 2 minutes)
  20 min    HX fouling +40 % and pump impeller wear -25 %, injected together
Usage:  python scripts/benchmark.py   (from backend/)
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from physics.loop_model import LoopInputs, LoopModel
from physics.params import DEFAULT_PARAMS
from physics.psychrometrics import wet_bulb_stull
from sim.twin import TwinSession


def run_scenario() -> dict:
    twin = TwinSession("benchmark")
    for minute in range(30):
        if minute == 5:
            twin.apply_action("burst")
        if minute == 15:
            twin.apply_action("heatwave")
        if minute == 20:
            twin.apply_action("fouling")
            twin.apply_action("pump_degradation")
        for _ in range(12):
            twin.advance(5.0)
    return twin.summary()


def transient_energy_closure() -> float:
    model = LoopModel(DEFAULT_PARAMS, rtol=1e-9)
    start = model.initial_state(45.0, 36.0, 30.0, 27.0)
    state = start.copy()
    for it_w, valve, t_db in ((85e3, 0.6, 22.0), (150e3, 0.9, 30.0), (150e3, 1.0, 38.0), (120e3, 1.0, 38.0)):
        inputs = LoopInputs(it_w, 230.0 / 60_000.0, valve, 28.0, t_db, float(wet_bulb_stull(t_db, 40.0)), 1050.0)
        for _ in range(300):
            state = model.integrate(state, 1.0, inputs)
    e_it, e_pump, _, e_rejected, e_fws = model.energies(state)
    stored = model.stored_energy_j(state) - model.stored_energy_j(start)
    return abs(e_it + e_pump + e_fws - e_rejected - stored) / (e_it + e_pump)


def main() -> None:
    started = time.perf_counter()
    summary = run_scenario()
    base, mpc = summary["baseline"], summary["mpc"]
    rows = [
        ("Cooling energy", "kWh", "cooling_kwh", 3),
        ("Average pPUE", "", "average_ppue", 4),
        ("Pump energy", "kWh", "pump_kwh", 3),
        ("Fan energy", "kWh", "fan_kwh", 3),
        ("Chiller energy", "kWh", "chiller_kwh", 3),
        ("Heat sold to district heating", "kWh", "heat_recovered_kwh", 1),
        ("Spray water", "L", "water_l", 1),
        ("Net energy cost", "$", "cost", 2),
        ("Peak junction temperature", "°C", "peak_t_chip_c", 1),
        ("Minimum margin to throttling", "K", "min_margin_k", 1),
        ("Time throttled", "s", "throttle_s", 0),
    ]
    print("| Metric (30 min scenario) | Baseline PID | AI MPC |")
    print("|---|---|---|")
    for label, unit, key, digits in rows:
        suffix = f" {unit}" if unit else ""
        print(f"| {label} | {base[key]:.{digits}f}{suffix} | {mpc[key]:.{digits}f}{suffix} |")
    saving_pct, cost_saving = summary["cooling_energy_saving_pct"], summary["cost_saving"]
    print(f"\nCooling energy saving: {saving_pct:.1f} %, cost saving ${cost_saving:.2f}")
    print(f"Transient energy closure error: {transient_energy_closure():.2e} (target < 1e-3)")
    print(f"Wall time: {time.perf_counter() - started:.1f} s")


if __name__ == "__main__":
    main()
