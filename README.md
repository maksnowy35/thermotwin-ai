# ThermoTwin AI

A digital twin of a **150 kW direct-to-chip liquid-cooled AI rack**: the GPU cold plates, the
coolant distribution unit (VFD pump, plate heat exchanger, control valve) and a facility plant
that sells waste heat to a district-heating network before it spends electricity on fans or a
trim chiller. Two control strategies run side by side on the same disturbances: a legacy
rule-based PID baseline and a model predictive controller that looks four minutes ahead at the
job scheduler's planned load. You can inject a training burst, a heatwave, heat-exchanger
fouling or pump cavitation and watch both plants respond, then ask an engineering copilot
what-if questions that it answers by running real closed-loop simulations.

![Live twin: P&ID coloured by coolant temperature, baseline vs MPC KPIs, synchronized telemetry](docs/screenshots/live-twin.png)

There is no mocked data: every number on screen comes from an RK45 integration of energy
balances whose closure is tested to 10⁻⁷ at steady state.

## Results

Reproducible with `python backend/scripts/benchmark.py` (30 simulated minutes: 85 kW steady
load, a 150 kW training burst from minute 5, a heatwave from minute 15, and HX fouling plus
pump wear injected together at minute 20):

| Metric (30 min scenario) | Baseline PID | AI MPC |
|---|---|---|
| Cooling energy | 4.979 kWh | 1.218 kWh |
| Average pPUE | 1.0846 | 1.0207 |
| Pump / fan / chiller energy | 1.915 / 2.114 / 0.951 kWh | 0.967 / 0.251 / 0.000 kWh |
| Heat sold to district heating | 19.9 kWh | 26.0 kWh |
| Spray water | 117.4 L | 2.5 L |
| Net energy cost (incl. IT power) | $9.17 | $8.11 |
| Peak junction temperature | 68.0 °C | 80.5 °C |
| Minimum margin to throttling | 17.0 K | 4.5 K |
| Time throttled | 0 s | 0 s |

The MPC used **75 % less cooling energy**, sold 31 % more heat and almost no spray water, by
running the loop warmer and slower. The cost is thermal margin: it is designed to keep 5 K,
and when fouling and pump wear were injected at the same moment during the heatwave the margin
dipped to 4.5 K for about a minute before the fault detector's estimates re-tuned the model. No
GPU throttled. The relative saving is large because the baseline is deliberately conservative
and the boundary is one rack; facility-level studies report 20–30 %.

## What is inside

| Area | Implementation |
|---|---|
| Fluid properties | 30 vol% propylene glycol: ρ, c_p, μ, k as functions of T, fitted to DOWCAL 200 datasheet values; water for the facility side |
| Thermal model | 4 lumped capacitances (junction, return, supply, facility loop) + 5 energy accumulators, `scipy.integrate.solve_ivp(method="RK45")` per 1 s control interval |
| Cold plates | ε-NTU closure of the `(T_chip − T_coldplate)/R_th` term, flow-dependent `R_th`, DVFS throttling above 85 °C |
| Hydraulics | Darcy–Weisbach piping (Swamee–Jain), laminar + inertial cold-plate Δp, chevron-plate HX Δp, VFD pump curve with affinity laws and impeller health |
| CDU heat exchanger | Counterflow ε-NTU, UA scaled with flow and properties (`Nu ∝ Re^0.7 Pr^0.4`), fouling resistance |
| Plant | District-heating recovery HX → dry cooler with adiabatic pads (wet-bulb via Stull 2011) → air-cooled trim chiller with Carnot-adjusted COP |
| KPIs | pPUE, WUE, margin to throttling, net energy cost ($/h), CO₂ |
| Control | Shared PI regulatory layer; baseline rules vs MPC (vectorised physics surrogate, ramp limits, scheduler look-ahead, offset-free bias, adaptive plant approach) |
| Fault detection | Residuals: measured vs clean-model UA (fouling), inverted pump curve (impeller health); hysteresis alarms stored in SQLite |
| Design sweep | Flow × cold-plate resistance × supply temperature, all stacked into one vectorised RK45 call; Pareto front + knee |
| Copilot | Tool calling over plain HTTP (OpenAI-compatible incl. Ollama / LM Studio, Anthropic) with an offline deterministic engine as default |
| Frontend | React 19, TypeScript, Vite, Tailwind v4, ECharts; live SVG P&ID; SSE telemetry |

## Quick start

**Docker** (one container, frontend served by the API):

```bash
docker compose up --build            # http://localhost:8000
```

**Local development** (Python 3.12+, Node 22):

```bash
cd backend
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt pytest hypothesis ruff mypy
.venv/bin/uvicorn app.main:app --reload --port 8000

cd ../frontend
npm ci && npm run dev                # http://localhost:5173, proxies /api to :8000
```

**Copilot with a local LLM on an 8 GB GPU** (tested target: RTX 3060 Ti, 16 GB RAM). The
simulation itself runs on the CPU; the GPU is only for the language model. Qwen3.5 9B in
Q4_K_M (~6.6 GB) fits in 8 GB of VRAM and handles tool calling well; `qwen3:8b` is the fallback.

```bash
ollama pull qwen3.5:9b
OPENAI_BASE_URL=http://localhost:11434/v1 OPENAI_MODEL=qwen3.5:9b .venv/bin/uvicorn app.main:app --port 8000
# or, with Docker and the NVIDIA Container Toolkit:
docker compose --profile llm up --build
docker compose exec ollama ollama pull qwen3.5:9b
```

Set `ANTHROPIC_API_KEY` instead to use a hosted model. With nothing configured the copilot uses
its offline engine, which parses the question, calls the same tools and renders a report.

**Tests and checks**

```bash
make test        # 68 pytest tests: physics, control, API, copilot
make lint        # ruff + mypy + tsc
make benchmark   # the results table above
```

## Architecture

```mermaid
flowchart LR
    subgraph Browser["Browser (React + ECharts)"]
        UI[P&ID, KPIs, charts]
        CP[Copilot drawer]
        PX[Pareto explorer]
    end
    subgraph API["FastAPI (async)"]
        TW["/api/twin/{id}/stream (SSE)"]
        ACT["/api/twin/{id}/action, settings"]
        SW["/api/sweep"]
        CH["/api/copilot/chat"]
    end
    subgraph Sim["Simulation core"]
        TM[TwinManager: per-session twins]
        TS[TwinSession: one scenario, two plants]
        CL1["ClosedLoopPlant: baseline rules → PI → RK45"]
        CL2["ClosedLoopPlant: MPC → PI → RK45"]
        FDD[Fault detection residuals]
        PAR[Vectorised Pareto sweep]
        CF[Counterfactual runner]
    end
    subgraph AI["Copilot"]
        PRV["Providers: OpenAI-compatible / Anthropic / offline"]
        TOOLS["Tools: telemetry, counterfactual, diagnosis, sweep"]
    end
    DB[(SQLite: runs, anomalies)]

    UI <-- frames 4 Hz --> TW
    UI --> ACT
    PX --> SW --> PAR
    CP --> CH --> PRV --> TOOLS
    TOOLS --> CF & PAR & TS
    TW --> TM --> TS --> CL1 & CL2
    CL1 & CL2 --> FDD
    TW --> DB
    CH --> DB
```

```
backend/
  physics/     properties, psychrometrics, hydraulics, heat_exchanger, cold_plate, plant, loop_model (RK45), kpis
  control/     pid, regulatory (shared PI layer), baseline, mpc, surrogate (vectorised model for the MPC)
  sim/         scenario, closed_loop, fdd, twin, counterfactual, pareto
  ai/          tools, local_agent (offline), providers (HTTP tool loops), copilot
  db/          SQLAlchemy 2 async models and repository
  app/         FastAPI factory, routers, settings, session manager
  tests/       test_physics, test_control, test_api, test_copilot
  scripts/     benchmark.py
frontend/src/  components (PidDiagram, KpiBoard, TelemetryCharts, ParetoExplorer, CopilotDrawer, ...), hooks, lib
docs/          PHYSICS.md (full formulation), DEPLOY.md, DEVELOPMENT.md, screenshots
```

## Governing equations (summary)

Full derivation, parameters and assumptions: [docs/PHYSICS.md](docs/PHYSICS.md).

$$C_{chip}\frac{dT_{chip}}{dt} = \dot Q_{IT}(t)\,\varphi(T_{chip}) - \frac{T_{chip} - T_{coldplate}}{R_{th}}, \qquad
\frac{T_{chip} - T_{coldplate}}{R_{th}} \equiv \dot q_{cp} = \varepsilon_{cp}\,\dot m c_p (T_{chip} - T_{sup}),\ \varepsilon_{cp} = 1 - e^{-1/(R_{th}\dot m c_p)}$$

$$\big(m_{ret}c_p + C_{m}\big)\frac{dT_{ret}}{dt} = \dot m\,[h(T_{sup}) - h(T_{ret})] + \dot q_{cp}$$

$$\big(m_{sup}c_p + C_{m}\big)\frac{dT_{sup}}{dt} = \dot m\,[h(T_{hx,out}) - h(T_{sup})] + P_{shaft}, \qquad
h(T_{hx,out}) = h(T_{ret}) - \frac{\varepsilon_{hx} C_{min}(T_{ret} - T_{fws})}{\dot m}$$

$$m_f c_w \frac{dT_{fws}}{dt} = \dot m_f c_w\,(T_{plant,out} - T_{fws}) + P_{shaft,f}$$

At steady state these reduce to $\dot Q = \dot m c_p \Delta T$ across the rack, CDU duty = IT heat +
pump work, and rejected heat = IT heat + both pumps' work. Hydraulics:
$\Delta p_{pump} = h^2 n^2 H_0 - b\dot V^2$, $P_{pump} = \dot V\Delta p / (\eta_{hyd}\eta_{motor})$.
Chiller: $COP = \eta_{II}\,T_{evap}/(T_{cond} - T_{evap})$ with $T_{cond}$ = dry-bulb + 12 K.

## Control

**Baseline (Mode A).** Fixed 32 °C supply, pump held at a constant 3 bar head, facility water
4 K below supply. Safe, simple, and pumping for the worst case all the time.

**MPC (Mode B).** Every 10 s the supervisor simulates ~115 candidate (supply temperature, flow)
targets over a 240 s horizon through a vectorised copy of the plant physics (properties frozen at
the operating point, exponential-Euler node updates, the same ε-NTU, pump and plant models). Each
candidate is approached at actuator ramp limits (1 K/min, 60 L/min per min), and its cost is
cooling electricity + spray water − sold heat, plus a small risk term near the margin. Candidates
whose predicted junction comes within 5 K of the throttle point are rejected. It sees the job
scheduler's planned load (a burst is announced 60 s ahead) and corrects its predictions with the
measured junction error (offset-free MPC). The fault detector's UA and pump-health estimates are
fed back into the surrogate, and a supply-temperature reset lowers the plant setpoint when the CDU
valve saturates. Both modes share the same PI loops, so the comparison isolates the setpoints.

"AI" here means model-based optimisation, not a neural network: the decision logic is fully
explainable and every plan is shown on screen (the dashed forecast on the junction chart).

## Fault detection and copilot

The detector compares the plant with a clean model of itself. Fouling appears as the ratio of
the clean-model UA to the measured UA (duty / LMTD); after an injected +40 % resistance the
estimate crosses the alarm threshold within about 15 simulated seconds and settles at 0.40. Pump wear comes from inverting the pump curve with
measured flow, Δp and speed (estimated 0.75 for an injected 0.75). Threshold crossings with
hysteresis become anomaly events in SQLite.

The copilot's tools are `get_live_telemetry`, `run_counterfactual` (with/without faults, both
controllers), `diagnose_faults` and `run_pareto_sweep`. LLM output is never used to drive the
plant; it is advisory and every number is grounded in a tool result. The offline engine handles
English and Polish questions such as *"What happens if pump efficiency drops by 30 % during a
150 kW burst?"*.

![Copilot running a counterfactual](docs/screenshots/copilot.png)

## Verification

`backend/tests` (68 tests, about 30 s):

| Check | Result |
|---|---|
| Steady-state energy balance (rack, CDU, plant, whole system) | closes to ~10⁻⁷ (spec < 10⁻³) |
| Transient bookkeeping: E_IT + E_pumps − E_rejected = ΔU | closes to ~10⁻¹³ over 20 min of steps |
| ε-NTU bounds | 0 < ε < 1 over 400 Hypothesis samples; monotone in NTU and C_r |
| Monotonicity | rack ΔT and junction rise fall strictly with flow (140 → 330 L/min) |
| Property fits | PG30 within 0.3 % (ρ), 0.5 % (c_p), 2 % (k), 3 % (μ) of datasheet points |
| Control | baseline holds 32.0 °C / 3.00 bar; MPC ramp limits respected; look-ahead before a burst; no throttling |
| Fault detection | fouling estimate 0.40 ± 0.05, pump health 0.75 ± 0.03, no false alarms when healthy |
| API / copilot | SSE stream, validation, persistence; OpenAI and Anthropic tool loops against mocked endpoints |

CI (`.github/workflows/ci.yml`) runs ruff, mypy, pytest, the frontend type-check/build and a
Docker build.

## Engineering trade-offs

* **Lumped rack instead of per-GPU nodes.** 72 identical packages in parallel are exactly one
  node with scaled capacity and conductance, so the junction temperature is right for uniform
  load and flow. It cannot show flow maldistribution or hot spots; that needs a manifold network
  model and is the next step.
* **ε-NTU cold-plate closure.** A mean-temperature closure lets the outlet exceed the chip at low
  flow; ε-NTU keeps the model physical at any flow and still reduces to the resistance form.
* **Enthalpy-consistent advection.** With temperature-dependent c_p, a plain `ṁ c_p ΔT` would leave
  a ~0.4 % energy error, four times the tolerance. Linear c_p gives an exact, invertible h(T).
* **RK45 with zero-order-hold control** rather than a stiff or DAE solver: the fastest time
  constant is ~12 s against a 1 s control step, so the system is not stiff and one step costs ~1 ms.
* **MPC by vectorised enumeration** rather than SLSQP/IPOPT: deterministic, constant time
  (~15–25 ms), no local minima or solver failures; resolution is limited by the grid, refined
  once around the best coarse point.
* **Frozen-property surrogate inside the MPC**: ~5,500 candidate-steps (115 candidates × 48 steps of
  5 s) in about 20 ms, at the price of model mismatch, which the bias correction and
  fault-detector feedback absorb.
* **Priority dispatch in the plant** (heat sale → free cooling → compressor) instead of optimal
  dispatch; it is what most plants do and keeps the MPC's lever honest (setpoints only).
* **SSE instead of WebSockets**: telemetry is one-way; commands are REST calls. SSE survives proxies
  and free-tier load balancers better.
* **One twin per browser session**, cloned from a pre-settled template, with a speed governor
  that slows simulated time rather than lagging when CPU runs out (free hosting gives a fraction
  of a core).

## Related work

* [ExaDigiT](https://arxiv.org/abs/2410.05133) (ORNL): open-source digital-twin framework for
  liquid-cooled exascale systems built on Modelica/FMU cooling models.
* [Jadhav & Liu 2026](https://arxiv.org/abs/2603.01198v3): Modelica twin of Frontier's cooling;
  flow-only optimisation saved 20.4 %, joint flow + supply temperature 30.1 %, ramp-constrained
  27.8 %. This project's MPC follows the same lesson: co-optimise both, respect ramp limits.
* [SustainDC](https://arxiv.org/abs/2408.07841) (HPE): multi-agent RL benchmark environments for
  data-center control.
* [DCTwin-CFD](https://github.com/CAP-GDCR/Dctwin-CFD) (NTU): automated OpenFOAM CFD for data halls.

ThermoTwin is narrower and more interactive: one AI rack, seconds-scale physics that runs in a
browser session, a head-to-head controller comparison with heat reuse, and fault injection with
residual-based diagnosis.

## Deployment

One container, one port: see [docs/DEPLOY.md](docs/DEPLOY.md) for Render (free tier, Blueprint
included), Railway and Fly.io.

## Limitations

The parameters describe a representative rack, CDU and plant, not a specific vendor. The rack is
lumped (see above), the facility loop is a dedicated slice rather than a shared header, the
district-heating network accepts heat above its 30 °C return without a booster heat pump, and
the trim chiller has no part-load curve. The load ripple is deterministic and stylised.
