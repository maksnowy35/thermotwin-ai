# Changelog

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
