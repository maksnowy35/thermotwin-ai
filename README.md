# ThermoTwin AI

[![CI](https://github.com/maksnowy35/thermotwin-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/maksnowy35/thermotwin-ai/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776ab)
![FastAPI](https://img.shields.io/badge/FastAPI-SSE-009688)
![React 19 + TypeScript](https://img.shields.io/badge/React_19-TypeScript-3178c6)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

A digital twin of a **150 kW direct-to-chip liquid-cooled AI rack**: the GPU cold plates, the
coolant distribution unit (VFD pump, plate heat exchanger, control valve) and a facility plant
that sells waste heat to a district-heating network before it spends electricity on fans or a
trim chiller. Two control strategies run side by side on the same disturbances: a legacy
rule-based PID baseline and a model predictive controller that looks four minutes ahead at the
job scheduler's planned load and learns where its own physics model is wrong. The rack is resolved into its 18 compute trays, fed in parallel
by real manifolds, so flow maldistribution and hot spots are part of the physics. You can inject
a training burst, a heatwave, heat-exchanger fouling, pump cavitation, a blocked cold plate or
aged thermal paste and watch both plants respond, then ask an engineering copilot what-if questions that it answers by
running real closed-loop simulations. An annual view runs every hour of a typical Warsaw year for
both strategies, with the heat sold either straight into a low-temperature network or through a
booster heat pump into a conventional 70 °C one.

![A 150 kW training burst, then a heatwave: both controllers respond side by side on the P&ID, KPIs and telemetry](docs/demo.gif)

There is no mocked data: every number on screen comes from an RK45 integration of energy
balances whose closure is tested to 10⁻⁷ at steady state.

## Results

Reproducible with `python backend/scripts/benchmark.py` (30 simulated minutes: 85 kW steady
load, a 150 kW training burst from minute 5, a heatwave from minute 15, and HX fouling plus
pump wear injected together at minute 20):

| Metric (30 min scenario) | Baseline PID | AI MPC |
|---|---|---|
| Cooling energy | 4.979 kWh | 1.225 kWh |
| Average pPUE | 1.0846 | 1.0208 |
| Pump / fan / chiller energy | 1.915 / 2.114 / 0.951 kWh | 0.973 / 0.252 / 0.000 kWh |
| Heat sold to district heating | 19.9 kWh | 25.9 kWh |
| Spray water | 117.4 L | 2.6 L |
| Net energy cost (incl. IT power) | $9.17 | $8.11 |
| Peak junction temperature (hottest tray) | 68.1 °C | 80.4 °C |
| Minimum margin to throttling | 16.9 K | 4.6 K |
| Time throttled | 0 s | 0 s |

The MPC used **75 % less cooling energy**, sold 30 % more heat and almost no spray water, by
running the loop warmer and slower. The cost is thermal margin: it is designed to keep 5 K,
and when fouling and pump wear were injected at the same moment during the heatwave the margin
dipped to 4.6 K for about a minute before the fault detector's estimates re-tuned the model. No
GPU throttled. The relative saving is large because the baseline is deliberately conservative
and the boundary is one rack; facility-level studies report 20–30 %.

### Hot spots

Half of tray 12's cold-plate micro-channels blocked at minute 1, a 150 kW burst at minute 4
(same script, 10 simulated minutes):

| Blocked cold plate + burst | Baseline PID | AI MPC | MPC without contingency check |
|---|---|---|---|
| Cooling energy | 0.885 kWh | 0.656 kWh | 0.984 kWh |
| Peak junction (tray 12) | 77.3 °C | 80.4 °C | 83.3 °C |
| Minimum margin to throttling | 7.7 K | 4.6 K | 1.7 K |
| Time throttled | 0 s | 0 s | 0 s |

The blocked tray gets about 60 % of the mean tray flow and runs 6–14 K above the rack median,
depending on load and controller; a rack-lumped model would only see the mean. Both controllers
raise a hot-spot alarm naming the tray within 15–25 s. The MPC then plans for the hottest tray,
and its contingency check (every plan must survive a nameplate burst announced mid-plan) keeps
it ready for the burst. Without the check it had settled at a cheap operating point it could not
leave in time: the margin fell to 1.7 K, and catching up cost chiller power, so it used 50 % more
energy as well. With the check the MPC still needs 26 % less cooling energy than the baseline.

### Learning the model's error

Thermal paste aged by 40 % on every package at minute 1 (pump-out / dry-out: extra die-to-plate
resistance that no model parameter or fault residual knows about), a 150 kW burst at minute 6:

| Aged thermal paste + burst | Baseline PID | AI MPC | MPC, correction in shadow mode |
|---|---|---|---|
| Cooling energy | 1.043 kWh | 0.462 kWh | 0.468 kWh |
| Peak junction (hottest tray) | 73.6 °C | 80.4 °C | 82.7 °C |
| Minimum margin to throttling | 11.4 K | 4.6 K | 2.3 K |
| Junction prediction error (RMS over the plan) | | 6.9 K physics, 1.0 K with correction | |

The physics model under-predicts every junction by P·ΔR, about 4 K at base load and 7.5 K at
nameplate. The offset-free bias catches the part it can see at base load, but the error grows
with power, so the burst eats the margin it thought it had. The learned correction picks up that
the error scales with load and holds the 5 K design margin to within 0.4 K, at slightly lower
cooling energy.

![MPC model learning: prediction error with and without the learned correction](docs/screenshots/learning.png)

![Rack heat map with a blocked cold plate: tray 12 starved of flow and outlined as the hot spot](docs/screenshots/hot-spot.png)

### A typical year

Every hour of a typical Warsaw year (1991–2020 normals, a training job in 40 % of the hours),
each at steady state; the MPC column is the operating point it settles at for that hour's load
and weather ([method](docs/PHYSICS.md#8-typical-year-and-annual-evaluation)):

| Typical Warsaw year, 40 % training | Baseline, direct | MPC, direct | Baseline, booster | MPC, booster |
|---|---|---|---|---|
| Cooling electricity | 38.7 MWh | 14.5 MWh | 37.8 MWh | 16.8 MWh |
| pPUE | 1.040 | 1.015 | 1.039 | 1.018 |
| Heat sold | 327 MWh | 569 MWh | 767 MWh | 749 MWh |
| Heat-pump electricity | – | – | 202 MWh | 145 MWh |
| ERE (energy reuse effectiveness) | 0.701 | 0.424 | 0.453 | 0.390 |
| Spray water | 14.1 m³ | 0.0 m³ | 11.1 m³ | 0.0 m³ |
| Net energy cost (incl. IT power) | 138.8 k$ | 126.7 k$ | 130.7 k$ | 119.9 k$ |
| CO₂ after heat credit | 285 t | 228 t | 268 t | 244 t |
| Minimum margin to throttling | 19.4 K | 5.1 K | 19.4 K | 5.5 K |

Over the year the MPC needs 63 % less cooling electricity with direct heat recovery and 56 % with
the booster, nearly nine tenths of it pump power: it holds the supply at its 44 °C limit except
while a training job needs the margin, so it moves far less coolant. With a direct connection,
warm water also sells 74 % more heat, because more of it is above the network's 30 °C return.
With the booster, sales are capped by the 70 °C network's demand and by the waste heat available,
so the source temperature mostly changes what the heat costs in compressor work: 29 % less with
the MPC for 2 % less heat sold, and ERE drops from 0.45 to 0.39. The trim chiller never runs in this year and the baseline's spray pads
run for about 80 hours. The yearly saving is 12.1 k$ and 57 t CO₂ with the direct connection.

![Annual energy: year totals, monthly cooling electricity and heat sold, typical-year weather and the supply-temperature duration curve](docs/screenshots/annual.png)

## What is inside

| Area | Implementation |
|---|---|
| Fluid properties | 30 vol% propylene glycol: ρ, c_p, μ, k as functions of T, fitted to DOWCAL 200 datasheet values; water for the facility side |
| Thermal model | 18 tray junction nodes + return, supply and facility-loop nodes + 5 energy accumulators, `scipy.integrate.solve_ivp(method="RK45")` per 1 s control interval |
| Cold plates | ε-NTU closure of the `(T_chip − T_coldplate)/R_th` term per tray, flow-dependent `R_th`, DVFS throttling per tray above 85 °C, blocked micro-channel fault |
| Rack manifolds | U- or Z-type supply and return headers with tee momentum (static regain, combining loss) and Darcy friction; per-tray flow split by fixed point + Newton, cached |
| Hydraulics | Darcy–Weisbach piping (Swamee–Jain), laminar + inertial cold-plate Δp, chevron-plate HX Δp, VFD pump curve with affinity laws and impeller health |
| CDU heat exchanger | Counterflow ε-NTU, UA scaled with flow and properties (`Nu ∝ Re^0.7 Pr^0.4`), fouling resistance |
| Plant | District-heating recovery HX, or a booster heat pump (Carnot-fraction COP) into a 70 °C network → dry cooler with adiabatic pads (wet-bulb via Stull 2011) → air-cooled trim chiller with Carnot-adjusted COP |
| KPIs | pPUE, WUE, ERE, margin to throttling, net energy cost ($/h), CO₂ |
| Control | Shared PI regulatory layer; baseline rules vs MPC (vectorised physics surrogate, ramp limits, scheduler look-ahead, offset-free bias, adaptive plant approach, hottest-tray scaling, burst contingency check, learned prediction-error model) |
| Fault detection | Residuals: measured vs clean-model UA (fouling), inverted pump curve (impeller health), per-tray junction spread (hot spots); hysteresis alarms stored in SQLite |
| Design sweep | Flow × cold-plate resistance × supply temperature, all stacked into one vectorised RK45 call; Pareto front + knee |
| Annual evaluation | Typical Warsaw year from 1991–2020 monthly normals (spline, seeded AR(1) weather, diurnal cycle); 8760 steady-state hours per strategy, the MPC's steady optimum from a supply × flow grid, in about a second |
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
make test        # 137 pytest tests: physics, manifolds, control, learning, climate, annual, API, copilot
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
        AY[Annual energy]
    end
    subgraph API["FastAPI (async)"]
        TW["/api/twin/{id}/stream (SSE)"]
        ACT["/api/twin/{id}/action, settings"]
        SW["/api/sweep"]
        AN["/api/annual"]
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
        YR["Annual evaluator: typical year × steady state"]
    end
    subgraph AI["Copilot"]
        PRV["Providers: OpenAI-compatible / Anthropic / offline"]
        TOOLS["Tools: telemetry, counterfactual, diagnosis, sweep, annual report"]
    end
    DB[(SQLite: runs, anomalies)]

    UI <-- frames 4 Hz --> TW
    UI --> ACT
    PX --> SW --> PAR
    AY --> AN --> YR
    CP --> CH --> PRV --> TOOLS
    TOOLS --> CF & PAR & TS & YR
    TW --> TM --> TS --> CL1 & CL2
    CL1 & CL2 --> FDD
    TW --> DB
    CH --> DB
```

```
backend/
  physics/     properties, psychrometrics, hydraulics, manifold, heat_exchanger, cold_plate, plant, loop_model (RK45), kpis
  control/     pid, regulatory (shared PI layer), baseline, mpc, surrogate (vectorised model for the MPC), residual (learned error)
  sim/         scenario, closed_loop, fdd, twin, counterfactual, pareto, climate (typical year), annual
  ai/          tools, local_agent (offline), providers (HTTP tool loops), copilot
  db/          SQLAlchemy 2 async models and repository
  app/         FastAPI factory, routers, settings, session manager
  tests/       test_physics, test_manifold, test_control, test_learning, test_climate, test_annual, test_api, test_copilot
  scripts/     benchmark.py
frontend/src/  components (PidDiagram, KpiBoard, TelemetryCharts, ParetoExplorer, AnnualReport, CopilotDrawer, ...), hooks, lib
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

These are written for one rack-equivalent node. In the model each of the 18 trays has its own
chip equation with its share $s_i\dot m$ of the flow (from the manifold network) and its own
throttling; the return node receives $\sum_i \dot q_{cp,i}$, which is what mixing the tray outlets gives.
At steady state the equations reduce to $\dot Q = \dot m c_p \Delta T$ across the rack, CDU duty = IT heat +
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

The surrogate is rack-lumped, but the margin is enforced on the hottest tray: the predicted
junction rise over supply is scaled by the hottest-to-mean ratio the fault detector measures
across the trays. Ramp-limited actuators also need a reserve: every candidate is run through a
second scenario in which a nameplate burst is announced two minutes into its plan, after which it
switches to the coldest supply and highest flow it can reach. Candidates that would throttle are
only used when nothing else holds the margin, and then the most nearly ready one is chosen. On the
healthy-rack benchmark this moved cooling energy by 0.5 %; with a blocked cold plate it is what
keeps the margin (table above).

**Hybrid physics + ML.** The MPC also learns its own prediction error. Each earlier plan is
compared with the junction temperature that followed (skipping plans the scheduler has since
made obsolete), and a ridge regression with exponential forgetting fits the error to four
features: planned power, planned power × horizon shape, the power step ahead and power × hot-spot
excess. None of them depends on the candidate supply temperature or flow, so the correction moves
all candidates' predictions alike and the physics alone decides how a decision changes the
outcome; an error model that saw the decisions would be queried far from its data by the
optimiser. There is no constant term: constant offsets are the bias's job, and a
power-proportional prior extrapolates to loads the model has not seen on the safe side. Every
sample is scored before it is learned from, so the error shown in the UI is out-of-sample, and the
correction is applied only while the physics is off by more than 0.75 K RMS and the model beats it
by 30 % (with hysteresis). Otherwise, or when switched off, it runs in shadow mode.

"AI" here means model-based optimisation, not a neural network: the decision logic is fully
explainable and every plan is shown on screen (the dashed forecast on the junction chart).

![Live twin during a burst and a heatwave: P&ID with the per-tray rack heat map, baseline vs MPC KPIs, synchronized telemetry](docs/screenshots/live-twin.png)

## Fault detection and copilot

The detector compares the plant with a clean model of itself. Fouling appears as the ratio of
the clean-model UA to the measured UA (duty / LMTD); after an injected +40 % resistance the
estimate crosses the alarm threshold within about 15 simulated seconds and settles at 0.40. Pump wear comes from inverting the pump curve with
measured flow, Δp and speed (estimated 0.75 for an injected 0.75). Hot spots come from the
per-accelerator junction temperatures every GPU reports: a tray more than 5 K above the rack
median at equal power raises an alarm naming the tray. Threshold crossings with hysteresis become
anomaly events in SQLite.

The copilot's tools are `get_live_telemetry`, `run_counterfactual` (with/without faults, both
controllers), `diagnose_faults`, `run_pareto_sweep` and `run_annual_report`. LLM output is never
used to drive the plant; it is advisory and every number is grounded in a tool result. The offline
engine handles English and Polish questions such as *"What happens if pump efficiency drops by
30 % during a 150 kW burst?"* or *"Ile ciepła sprzedamy w roku z pompą ciepła?"*.

![Copilot running a counterfactual](docs/screenshots/copilot.png)

## Verification

`backend/tests` (137 tests, about 60 s):

| Check | Result |
|---|---|
| Steady-state energy balance (rack, CDU, plant, whole system) | closes to ~10⁻⁷ (target < 10⁻³) |
| Transient bookkeeping: E_IT + E_pumps − E_rejected = ΔU | closes to ~10⁻¹³ over 20 min of steps |
| ε-NTU bounds | 0 < ε < 1 over 400 Hypothesis samples; monotone in NTU and C_r |
| Monotonicity | rack ΔT and junction rise fall strictly with flow (140 → 330 L/min) |
| Property fits | PG30 within 0.3 % (ρ), 0.5 % (c_p), 2 % (k), 3 % (μ) of datasheet points |
| Tray resolution | 18 equal trays reproduce the lumped rack to 10⁻⁶ K; tray outlets mix exactly to the return temperature; energy closes with uneven shares and a blocked plate |
| Manifolds | flow conserved to 10⁻¹²; friction-dominated headers favour Z-type, momentum-dominated U-type; network Δp within 1 % of the lumped curve |
| Control | baseline holds 32.0 °C / 3.00 bar; MPC ramp limits respected; look-ahead before a burst; no throttling |
| Fault detection | fouling estimate 0.40 ± 0.05, pump health 0.75 ± 0.03, blocked tray named, no false alarms when healthy |
| Hot spots | MPC keeps a half-blocked tray out of throttling through a burst; the contingency check buys > 1.5 K of margin |
| Learning | recovers a power-proportional error from noisy samples; stays in shadow mode with few samples or no structure; after paste aging the learned error is < 30 % of the physics error and buys > 1.5 K of margin without extra energy |
| Booster heat pump | delivered heat = source heat + compressor work to 10⁻¹²; COP below Carnot and never falling as the source warms; facility water never cooled below its setpoint; pPUE unchanged, ERE and cost book the compressor against the heat sold |
| Typical year | monthly means equal the 1991–2020 normals to 10⁻⁶ K, daily ranges within 0.6 K and mean RH within 2 points of theirs; frost below −10 °C and afternoons near 30 °C; reproducible from the seed |
| Annual evaluation | rejected heat equals the CDU duty at every feasible point; MPC keeps ≥ 5 K in all 8760 hours with no unmet hour; monthly sums equal the totals; the booster sells more heat at a lower ERE |
| API / copilot | SSE stream, validation, persistence; OpenAI and Anthropic tool loops against mocked endpoints |

CI (`.github/workflows/ci.yml`) runs ruff, mypy, pytest, the frontend type-check/build and a
Docker build.

## Engineering trade-offs

* **Trays, not packages.** The 4 packages of a tray share a cold-plate loop and get the same
  flow, so one node per tray loses nothing; the 18 trays are what the manifolds share flow
  between. The pump still works against the lumped system curve and the network only decides
  the split, so a blocked tray's extra ~3.5 % of rack pressure drop is ignored.
* **Learned correction on top of physics, not instead of it.** A black-box surrogate would need
  far more data than one session produces and could not be trusted outside it. Keeping the
  physics for the decisions and learning only a decision-independent, power-proportional error
  term needs a few hundred samples, extrapolates conservatively and stays explainable (four
  weights in K).
* **Hot-spot scaling instead of a tray-resolved surrogate.** The MPC's surrogate stays lumped
  (115 candidates × 48 steps in ~15 ms); scaling its junction rise by the measured
  hottest-to-mean ratio, with the offset-free bias on top, tracks the hottest tray to about
  0.5 K at steady state.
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
* **Steady state per hour for the annual view.** The loop settles in minutes, so each hour of
  the year is a steady state, and both strategies over 8760 hours (456 grid points per hour for
  the MPC) evaluate in about a second instead of hours of RK45. The price: bursts, ramps and the
  MPC's contingency reserve are not in the annual numbers, so the MPC column is the steady optimum
  the live controller converges to, not a simulation of it.
* **A synthetic typical year instead of a weather file**: no download or licence, every input
  traceable to a published normal, reproducible from a seed. Weather persistence beyond the AR(1)
  day-to-day anomaly (a week-long heatwave) is not represented.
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

The parameters describe a representative rack, CDU and plant, not a specific vendor. Packages
within a tray are identical and the pump sees the lumped system curve (see above), the facility
loop is a dedicated slice rather than a shared header, district-heating demand is a degree-day
profile rather than a network model, the booster's COP is a fixed fraction of Carnot, and the trim
chiller has no part-load curve. The load ripple is deterministic and stylised. The annual figures
are hour-by-hour steady states over a synthetic typical year: they leave out transients and do not
stand in for a measured reference year.

## License

MIT, see [LICENSE](LICENSE).
