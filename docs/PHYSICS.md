# ThermoTwin AI — Physics formulation

This document is the single source of truth for the equations implemented in
`backend/physics/`. Units are SI unless stated; temperatures in the code are °C,
converted to K only where an absolute temperature is required (Carnot COP).

## 1. System boundary

```
 GPU rack (72 cold-plated packages)          CDU                      Facility plant
 ┌──────────────┐  T_ret   ┌─────────────┐  T_fwr  ┌──────────────────────────────────────────┐
 │ chip node    │────────▶│ plate HX     │───────▶│ DH recovery HX → dry cooler → trim chiller │
 │ cold plates  │          │ (ε-NTU)      │         │ (district   (adiabatic   (air-cooled,       │
 │              │◀────────│ 3-way valve  │◀───────│  heating)    assist)      Carnot-adjusted)  │
 └──────────────┘  T_sup   │ VFD pump     │  T_fws  └──────────────────────────────────────────┘
        TCS loop: 30 vol% propylene glycol          FWS loop: water, fixed flow 4.5 kg/s
```

* **TCS** (technology cooling system) — the rack-side glycol loop driven by the CDU VFD pump.
* **FWS** (facility water system) — water loop between CDU and the heat-rejection plant.
* The 150 kW rack is lumped into one *rack-equivalent* package: 72 identical packages in
  parallel are exactly equivalent to one node with 72× the heat capacity, 72× the
  conductance and 72× the flow, so the per-package junction temperature equals the lumped one.

## 2. Coolant properties (PG30, 30 vol% propylene glycol)

Correlations fitted by this project to manufacturer tabulated data for a 30 vol% PG heat-transfer
fluid (DOWCAL™ 200, 0–100 °C; T in °C):

| Property | Correlation | Data points reproduced |
|---|---|---|
| ρ [kg/m³] | 1041.0 − 0.60·T | 1041 / 1026 / 1011 / 981 at 0 / 25 / 50 / 100 °C |
| c_p [J/(kg·K)] | 3820 + 2.68·T | 3.82 / 3.89 / 3.95 / 4.09 kJ/(kg·K) |
| k [W/(m·K)] | 0.417 + 1.32·10⁻³·T − 6.4·10⁻⁶·T² | 0.417 / 0.446 / 0.467 / 0.489 |
| μ [mPa·s] | exp(−3.896 + 702.7 / (T + 118.08)) (Vogel) | 7.81 / 2.78 / 1.33 / 0.51 |

Because c_p is linear in T, the specific enthalpy is exact and invertible:

$$h(T) = c_0 T + \tfrac{1}{2} c_1 T^2, \qquad T(h) = \frac{-c_0 + \sqrt{c_0^2 + 2 c_1 h}}{c_1}$$

Every advective term uses $\dot m\,[h(T_a) - h(T_b)]$, which equals
$\dot m\,c_p(\bar T)\,(T_a - T_b)$ exactly. That is what makes the energy bookkeeping close to
solver tolerance instead of to ~0.4 % (the error a constant-c_p shortcut would leave).

Facility water: ρ from Tanaka et al. (2001), μ from the Vogel equation, c_p = 4180 J/(kg·K).

## 3. Transient lumped-capacitance model (RK45)

State vector (4 temperatures + 5 energy accumulators used for verification):

$$x = [T_{chip},\ T_{ret},\ T_{sup},\ T_{fws},\ E_{IT},\ E_{pump,TCS},\ E_{HX},\ E_{rej},\ E_{pump,FWS}]$$

**Chip node** (junction + package + cold-plate base):

$$C_{chip}\frac{dT_{chip}}{dt} = \dot Q_{IT}(t)\,\varphi(T_{chip}) - \dot q_{cp}$$

**Cold-plate heat rate** — the classic $(T_{chip} - T_{coldplate})/R_{th}$ term, closed with the
ε-NTU relation for an isothermal wall so that the coolant can never leave hotter than the chip:

$$\dot q_{cp} = \varepsilon_{cp}\,\dot m c_p\,(T_{chip} - T_{sup}),\quad
\varepsilon_{cp} = 1 - e^{-NTU},\quad NTU = \frac{1}{R_{th}\,\dot m c_p}$$

Equivalently $T_{coldplate} = T_{chip} - \dot q_{cp} R_{th}$, i.e. the textbook resistance form holds literally.

**Thermal resistance vs flow** (per package; laminar developing flow in micro-channels):

$$R_{th} = R_{cond} + R_{conv,ref}\left(\frac{\dot V}{\dot V_{ref}}\right)^{-0.5}$$

**Cold-plate / return fluid node**:

$$\left(m_{ret} c_p(T_{ret}) + C_{m,ret}\right)\frac{dT_{ret}}{dt} = \dot m\,[h(T_{sup}) - h(T_{ret})] + \dot q_{cp}$$

**Supply node** (CDU reservoir + supply piping; receives the pump's shaft power as heat):

$$\left(m_{sup} c_p(T_{sup}) + C_{m,sup}\right)\frac{dT_{sup}}{dt} = \dot m\,[h(T_{hx,out}) - h(T_{sup})] + P_{shaft,TCS}$$

**Facility supply node**:

$$m_f c_w\frac{dT_{fws}}{dt} = \dot m_f c_w (T_{plant,out} - T_{fws}) + P_{shaft,FWS}$$

**GPU throttling** (DVFS) — piecewise-linear power cap above $T_{max}$ = 85 °C:

$$\varphi = \mathrm{clip}\!\left(1 - (1-\varphi_{min})\frac{T_{chip}-T_{max}}{\Delta T_{band}},\ \varphi_{min},\ 1\right)$$

At steady state the model reduces to $\dot Q_{IT} = \dot m c_p (T_{ret} - T_{sup})$ and
$T_{chip} = T_{sup} + \dot Q_{IT}/(\varepsilon_{cp}\dot m c_p)$.

## 4. Hydraulics and pumping power

TCS system pressure drop, evaluated with temperature-dependent ρ and μ:

| Element | Law |
|---|---|
| Cold plates | $\Delta p = \Delta p_{ref}\,[f_v\,\frac{\mu}{\mu_{ref}}\frac{\dot V}{\dot V_{ref}} + (1-f_v)\frac{\rho}{\rho_{ref}}(\frac{\dot V}{\dot V_{ref}})^2]\cdot s_R^{-1.5}$ (laminar + inertial; $s_R$ = cold-plate design scale) |
| Manifolds + quick disconnects | $\Delta p = k\,\rho\,\dot V^2$ (minor losses) |
| CDU plate HX, hot side | $\Delta p \propto \rho^{0.8}\mu^{0.2}\dot V^{1.8}$ (chevron plates, $f \propto Re^{-0.2}$) |
| Piping (DN65, 45 m eq.) | Darcy–Weisbach, $\Delta p = f\frac{L}{D}\frac{\rho v^2}{2}$, Swamee–Jain friction factor |

Centrifugal pump with VFD (affinity laws) and an impeller-health factor $h$:

$$\Delta p_{pump} = h^2 n^2 H_0 - b\,\dot V^2$$

The operating point is the intersection with the system curve (Brent's method). Impeller wear /
cavitation (h = 0.75) cuts the flow delivered at a given speed by 25 % and the hydraulic efficiency
by 25 %:

$$P_{shaft} = \frac{\dot V\,\Delta p}{\eta_{hyd}},\quad P_{el} = \frac{P_{shaft}}{\eta_{motor+VFD}},\quad
\eta_{hyd} = h\,\eta_{BEP}\left[1 - \left(\frac{\dot V}{n\dot V_{BEP}} - 1\right)^2\right]$$

This is the familiar $P_{pump} = \dot m\Delta P/(\rho\,\eta_{pump})$ with $\eta_{pump} = \eta_{hyd}\eta_{motor+VFD}$.

## 5. CDU plate heat exchanger (ε-NTU, counterflow)

$$\varepsilon = \frac{1 - e^{-NTU(1-C_r)}}{1 - C_r e^{-NTU(1-C_r)}},\qquad \varepsilon\big|_{C_r=1} = \frac{NTU}{1+NTU}$$

$$\frac{1}{UA} = (1 + f_{foul})\left[R_h\Big(\tfrac{\dot m_h}{\dot m_{h,ref}}\Big)^{-0.7}\Pi_h + R_c\Big(\tfrac{\dot m_c}{\dot m_{c,ref}}\Big)^{-0.7}\Pi_c + R_w\right]$$

$\Pi = (k/k_{ref})^{-0.6}(c_p/c_{p,ref})^{-0.4}(\mu/\mu_{ref})^{0.3}$ follows from $Nu \propto Re^{0.7}Pr^{0.4}$.
Fouling fault: $f_{foul} = 0.4$ (+40 % thermal resistance). The 3-way valve sets the facility
flow through the HX ($u_v\dot m_f$); the bypass mixes back, so $T_{fwr} = T_{fws} + \dot q_{hx}/(\dot m_f c_w)$.
The hot outlet comes from the enthalpy balance $h(T_{hx,out}) = h(T_{ret}) - \dot q_{hx}/\dot m$.

## 6. Facility heat-rejection plant (priority: revenue → free → compressor)

1. **District-heating recovery HX** (counterflow ε-NTU against the DH return at 30 °C):
   $\dot q_{DH} = \min(\varepsilon C_{min}(T_{fwr} - T_{DH,in}),\ \dot Q_{DH,demand}(T_{db}),\ \dot q_{needed})$.
   Demand follows heating degree-days with a 35 % domestic-hot-water base load.
2. **Dry cooler with adiabatic assist** — capacity $\varepsilon_{max}\dot m_f c_w (T - T_{air})$, with
   $T_{air} = T_{db}$, or $T_{db} - \varepsilon_{pad}(T_{db} - T_{wb})$ when spraying (above 24 °C and only
   when dry mode is short of duty). Fan power follows the cube law of fan speed; spray water =
   evaporated water (air flow × c_p,air × ΔT_air / h_fg) plus 15 % bleed.
3. **Trim chiller** (air-cooled, 120 kW) — Carnot-adjusted COP:

$$COP = \mathrm{clip}\!\left(\eta_{II}\frac{T_{evap}}{T_{cond} - T_{evap}},\ 1.8,\ 9\right),\quad
T_{evap} = T_{chw} - 5\,K,\quad T_{cond} = T_{db} + 12\,K$$

Wet-bulb temperature from dry-bulb and RH via Stull (2011).

## 7. KPIs

| KPI | Definition |
|---|---|
| pPUE | $(P_{IT} + P_{cooling})/P_{IT}$, cooling = TCS pump + FWS pump + fans + chiller |
| WUE | site water use [L/h] / IT power [kW] → L/kWh |
| Thermal margin | $T_{max} - T_{chip}$ |
| Net energy cost | $(P_{IT} + P_{cooling})\,c_e + \dot V_{water} c_w - \dot q_{DH} c_{heat}$ [$/h] |
| CO₂ | grid emissions of $P_{IT} + P_{cooling}$ minus boiler emissions displaced by recovered heat |

## 8. Verification targets (backend/tests/test_physics.py)

* Steady state: rack, CDU, plant and whole-system energy balances close to < 0.1 %.
* Transient: $E_{IT} + E_{pump} - E_{rej} = \Delta U$ (stored energy) to < 0.1 % of throughput.
* ε-NTU: $0 < \varepsilon < 1$ over a property-based random sweep; monotone in NTU, anti-monotone in $C_r$.
* Monotonicity: higher flow → lower rack ΔT and lower junction temperature at constant load.
