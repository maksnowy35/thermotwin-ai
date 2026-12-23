# Changelog

## 0.3.0

Hybrid physics + ML in the MPC.

- MPC learns its own junction prediction error: ridge regression with forgetting on
  decision-independent, power-proportional features, trained on earlier plans versus what followed.
  Scored before learning (prequential), applied only when the physics is materially wrong and the
  model clearly beats it, with hysteresis; otherwise shadow mode.
- New fault: aged thermal paste (extra die-to-plate resistance on every package), unknown to the model.
- When no plan is burst-ready, the MPC picks the most nearly ready one instead of the cheapest.
- Copilot: model-mismatch diagnosis from the learned error; aged-paste counterfactuals.
- UI: model-learning card (physics vs learned error, correction, shadow-mode switch).
- Benchmark: aged thermal paste + burst scenario.

## 0.2.0

Rack flow distribution.

- Physics: the rack is resolved into 18 trays of 4 packages. A manifold network (U- or Z-type
  headers with tee momentum and friction) splits the flow between them; each tray has its own
  junction node, outlet temperature and throttling. Equal shares reproduce the 0.1 model exactly.
- New fault: blocked cold-plate micro-channels on one tray.
- Fault detection: per-tray hot-spot alarm naming the tray; hottest-to-mean rise ratio estimate.
- MPC: margin enforced on the hottest tray; burst contingency check on every candidate; when no
  plan holds the margin it minimises the exceedance over the horizon instead of its peak.
- Copilot: hot-spot diagnosis, blocked-plate counterfactuals (English and Polish).
- UI: per-tray rack heat map with flow bars and tooltips, manifold toggle, hot-spot KPIs.
- Benchmark: blocked cold plate + burst scenario.

## 0.1.0

First public version.

- Physics: PG30 coolant properties, hydraulics with a VFD pump curve, ε-NTU CDU and district-heating
  heat exchangers, adiabatic dry cooler, air-cooled trim chiller, RK45 lumped loop model with energy
  accumulators.
- Control: shared PI regulatory layer, rule-based baseline, model predictive supervisor on a vectorised
  surrogate with ramp limits and scheduler look-ahead.
- Simulation: side-by-side twin sessions, residual-based fault detection, counterfactual runs,
  vectorised Pareto sweep.
- API: FastAPI with SSE telemetry, scenario injection, SQLite history.
- Copilot: tool calling over OpenAI-compatible and Anthropic APIs, offline engine as default.
- Frontend: live P&ID, KPI comparison, synchronized telemetry charts, Pareto explorer, event log,
  copilot drawer.
- Docker image, compose profile with a local Ollama, Render / Railway / Fly configs, CI.
