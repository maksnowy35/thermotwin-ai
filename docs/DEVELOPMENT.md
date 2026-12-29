# Developer notes

## Commands

```bash
# backend (from backend/)
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt pytest hypothesis ruff mypy
.venv/bin/uvicorn app.main:app --reload --port 8000
.venv/bin/pytest                       # ~60 s; tests/test_physics.py is the physics gate
.venv/bin/ruff check . && .venv/bin/mypy physics control sim ai db app
.venv/bin/python scripts/benchmark.py  # numbers quoted in the README

# frontend (from frontend/)
npm ci && npm run dev                  # :5173, proxies /api to :8000
npm run build                          # tsc --noEmit + vite build
```

## Layout

- `backend/physics/` — pure physics, vectorised NumPy where the MPC and the sweep need it. `loop_model.py` is the RK45 ODE.
- `backend/control/` — `regulatory.py` (PI loops shared by both modes), `baseline.py`, `mpc.py` + `surrogate.py`.
- `backend/sim/` — `closed_loop.py` (one controlled plant), `twin.py` (scenario + two plants), `fdd.py`,
  `counterfactual.py`, `pareto.py`, `scenario.py`, `climate.py` (typical year), `annual.py` (steady-state year).
- `backend/ai/` — `tools.py` (what the copilot can call), `local_agent.py` (offline engine), `providers.py`
  (HTTP tool loops), `copilot.py` (provider selection and fallback).
- `backend/app/` — FastAPI factory, routers, per-session twin manager, settings.
- `frontend/src/` — `hooks/useTwin.ts` (session + SSE), `components/` (`PidDiagram` is the centrepiece),
  `lib/` (types mirroring the backend telemetry, coolant colour scale, ECharts setup).

## Conventions

- Python: PEP 8, line length 120, guard clauses, `logging` instead of prints, comments explain *why*.
  Small functions and classes, no deep inheritance. LLM providers use `httpx`, no vendor SDKs.
- Physics changes keep `tests/test_physics.py` green: steady closure < 1e-3, transient bookkeeping,
  0 < ε < 1, monotonicity. Advection uses enthalpy differences (`PG30.enthalpy`), never `cp*ΔT` with a frozen cp.
- Both controllers share `RegulatoryLayer`; only their setpoints may differ, so comparisons stay fair.
- Telemetry field names are shared: change `sim/closed_loop.py::telemetry` and `frontend/src/lib/types.ts` together.
- Frontend colours (ISA-101 style): grey console; hue only for coolant temperature, the two controllers
  (baseline `#12a08f`, MPC `#a985f5`, checked for colour-vision deficiency) and alarms (warning `#e9a93a`,
  critical `#ec5b5b`, always with an icon and a label). Tokens live in `src/index.css` (`@theme`).

## Gotchas

- SQLAlchemy's asyncio extension needs `greenlet`, hence `sqlalchemy[asyncio]` in the requirements.
- TypeScript is v7; ECharts option props are typed as `EChartsCoreOption`, and ECharts is imported modularly.
- A fresh `TwinSession` takes a few seconds to settle; `TwinManager` warms one template at start-up and clones it.
- `run_annual` is memoised per (mode, training share, seed); the first call for a new combination takes about a second.
