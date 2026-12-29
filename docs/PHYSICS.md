# ThermoTwin AI — Physics formulation

This document is the single source of truth for the equations implemented in
`backend/physics/`. Units are SI unless stated; temperatures in the code are °C,
converted to K only where an absolute temperature is required (Carnot COP).

## 1. System boundary

```
 GPU rack (18 trays x 4 packages)            CDU                      Facility plant
 ┌──────────────┐  T_ret   ┌─────────────┐  T_fwr  ┌──────────────────────────────────────────┐
 │ chip node    │────────▶│ plate HX     │───────▶│ DH recovery HX → dry cooler → trim chiller │
 │ cold plates  │          │ (ε-NTU)      │         │ (district   (adiabatic   (air-cooled,       │
 │              │◀────────│ 3-way valve  │◀───────│  heating)    assist)      Carnot-adjusted)  │
 └──────────────┘  T_sup   │ VFD pump     │  T_fws  └──────────────────────────────────────────┘
        TCS loop: 30 vol% propylene glycol          FWS loop: water, fixed flow 4.5 kg/s
```

* **TCS** (technology cooling system) — the rack-side glycol loop driven by the CDU VFD pump.
* **FWS** (facility water system) — water loop between CDU and the heat-rejection plant.
* The 150 kW rack has 18 compute trays of 4 accelerator packages. The trays are parallel
  branches between a vertical supply header and a return header (section 4a), so they can get
  different flows. Each tray is one node: its 4 identical packages in parallel are exactly one
  node with 4× the capacity, conductance and flow. With equal flow shares and clean cold plates
  the 18 tray nodes reduce exactly to one rack-equivalent node (tested to 10⁻⁶ K).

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

State vector (18 tray junctions, 3 fluid temperatures, 5 energy accumulators used for verification):

$$x = [T_{chip,1},\dots,T_{chip,18},\ T_{ret},\ T_{sup},\ T_{fws},\ E_{IT},\ E_{pump,TCS},\ E_{HX},\ E_{rej},\ E_{pump,FWS}]$$

**Tray chip node** (4 × junction + package + cold-plate base), tray $i$ with flow share $s_i$
from the manifold network:

$$\frac{C_{chip}}{18}\frac{dT_{chip,i}}{dt} = \frac{\dot Q_{IT}(t)}{18}\,\varphi(T_{chip,i}) - \dot q_{cp,i}$$

The equations below are written for one rack-equivalent node; per tray, replace $\dot m$ by
$s_i\dot m$ and $R_{th}$ by the tray's value. The return node receives $\sum_i \dot q_{cp,i}$, which
is exactly what mixing the 18 tray outlets in the return header gives.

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

**Blocked micro-channels** (fault): a share $b$ of one tray's cold-plate channels blocked. The
open channels keep $(1-b)$ of the wetted area but carry the whole tray flow faster; with
$h \propto v^{0.5}$ the convective conductance at equal tray flow scales as $(1-b)^{0.5}$, and the
tray also gets less flow (section 4a).

**Aged thermal interface** (fault): $R_{cond} \to (1 + d)\,R_{cond}$ on every package, with $d = 0.4$
for paste pump-out or dry-out. In series with the cold plate it raises every junction by
$\approx \dot Q_{package}\,d\,R_{cond}$ (7.5 K at nameplate); the ε-NTU closure only adds a second-order
term. The MPC's surrogate keeps the design value, which is what its learned correction has to find.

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

## 4a. Rack manifolds and the flow split between trays

Each tray branch (4 cold plates in parallel, quick disconnects, hoses) follows

$$\Delta p_i = a_i q_i + c_i q_i^2,\qquad
a_i = \frac{f_v\,\Delta p_{cp,ref}\,\mu/\mu_{ref}}{q_{ref}(1-b_i)},\qquad
c_i = \left[\frac{(1-f_v)\Delta p_{cp,ref}}{(1-b_i)^2} + \Delta p_{loc,ref}\right]\frac{\rho/\rho_{ref}}{q_{ref}^2}$$

with $q_{ref}$ = 230/18 L/min and $\Delta p_{loc,ref}$ = 0.36 bar for the quick disconnects and hoses.
The vertical headers (42 mm bore, one tee per 2U tray) change pressure along the height:

| Header effect | Law, per tee or segment |
|---|---|
| Supply header (dividing), static regain where it slows down | $+C_{div}\,\tfrac{\rho}{2}(W_{in}^2 - W_{out}^2)$, $C_{div} = 0.8$ |
| Return header (combining), branch inflow has no axial momentum | $-C_{comb}\,\tfrac{\rho}{2}(W_{out}^2 - W_{in}^2)$, $C_{comb} = 2$ |
| Wall friction between tees | $-f\,\tfrac{L}{D}\tfrac{\rho W^2}{2}$, Swamee–Jain |

U-type: supply enters and return leaves at the bottom; Z-type: return leaves at the top (reverse
return). The branch flows solve $\Delta p_i(q_i) = p_{s,i}(q) - p_{r,i}(q)$ with $\sum q_i = \dot V$:
a relaxed fixed point on the flows, and inside it a Newton solve for the inlet pressure (the summed
branch flow is increasing and concave in it). It converges in about 13 iterations. Shares move by
well under 0.1 % per L/min, so they are cached on a 1 L/min × 1 K grid.

Which layout is more uniform depends on the regime. With friction-dominated headers Z-type wins
(equal path lengths); with momentum-dominated headers U-type wins, because static regain in the
supply header rises along the height like the return header's pressure does. In this rack the tee
momentum dominates: at 230 L/min (2.8 m/s in the header) each header loses about 1 kPa to friction,
against 2.8 kPa of static regain in the supply header and 7.8 kPa of combining loss in the return
header. U-type then spreads the tray flows by 3.5 % and Z-type by 5.3 %; both regimes are
reproduced in `tests/test_manifold.py`.

The branch-local loss is calibrated so that the network's inlet-to-outlet pressure drop matches
the lumped cold-plate + manifold terms of section 4 within 0.3 % from 150 to 330 L/min. The pump
works against the lumped system curve; the network decides only how the flow is shared (a blocked
tray adds ≈ 3.5 % to the rack's pressure drop, which the lumped curve does not see).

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

### 6a. Booster heat pump (district-heating mode "booster")

A conventional (3rd-generation) network needs about 70 °C, which waste heat at 35–45 °C cannot
feed directly. In booster mode step 1 is replaced by a heat pump whose evaporator cools the
facility water and whose condenser heats the network's supply line:

$$\dot Q_{del} = \dot Q_{src} + W,\qquad COP = \frac{\dot Q_{del}}{W} = \mathrm{clip}\!\left(\eta_{II}\frac{T_{cond}}{T_{cond} - T_{evap}},\ 1.5,\ 7\right)$$

with $T_{cond}$ = 70 °C + 3 K, $T_{evap} = T_{fwr} - \dot q_{src}/(\dot m_f c_w) - 3\,K$ (the water leaving the
evaporator, found by four fixed-point passes) and $\eta_{II} = 0.5$. The network takes up to
$\dot Q_{del,max}(T_{db})$, the same degree-day shape scaled to a 200 kW booster, so
$\dot q_{src} = \min\big(\dot Q_{del,max}(1 - 1/COP),\ \dot q_{needed}\big)$. Warmer facility water raises
$T_{evap}$ and the COP: about 3.5 with 30 °C facility water and 4.4 with 40 °C at part load. The heat sold is
$\dot Q_{del}$ and is priced as high-grade heat; the compressor electricity $W$ is not cooling
power, so it stays out of pPUE and appears in ERE and in the cost.

## 7. KPIs

| KPI | Definition |
|---|---|
| pPUE | $(P_{IT} + P_{cooling})/P_{IT}$, cooling = TCS pump + FWS pump + fans + chiller |
| WUE | site water use [L/h] / IT power [kW] → L/kWh |
| Thermal margin | $T_{max} - \max_i T_{chip,i}$ (hottest tray) |
| ERE | $(P_{IT} + P_{cooling} + W_{HP} - \dot Q_{sold})/P_{IT}$ (The Green Grid's energy reuse effectiveness) |
| Net energy cost | $(P_{IT} + P_{cooling} + W_{HP})\,c_e + \dot V_{water} c_w - \dot Q_{sold} c_{heat}$ [$/h]; high-grade heat is priced higher |
| CO₂ | grid emissions of $P_{IT} + P_{cooling} + W_{HP}$ minus boiler emissions displaced by the heat sold |

## 8. Typical year and annual evaluation

**Weather** (`sim/climate.py`). Hourly dry-bulb temperature and RH for Warsaw, synthesised from
1991–2020 monthly normals (WMO 12375; sources in the module docstring): a periodic cubic spline
through the monthly means, corrected until every month averages to its normal; a seeded AR(1)
day-to-day anomaly (persistence 0.75, σ from 5.5 K in January to 2.0 K in July) with its monthly
means removed; a cosine diurnal cycle with the month's mean daily range, warmest at 15:00; a
daily-constant vapour pressure that reproduces the monthly mean RH. Wet bulb via Stull (2011).
It is a statistically faithful year, not a measured test reference year.

**Load.** 85 kW of inference with a ±4 % daily swing; training jobs at 150 kW, 4–36 h long, with
exponential gaps sized to a chosen share of the hours.

**Steady state per hour** (`sim/annual.py`). The slowest loop time constant is minutes, so each
hour is evaluated at steady state: rack heat balance $T_{ret} = T_{sup} + \dot Q_{IT}/(\dot m c_p)$,
pump speed from the system curve, the most starved tray of a clean rack for the junction
($\varepsilon$-NTU per tray), CDU capacity at a fully open valve, and the plant model of section 6
at the facility-water setpoint.

* **Baseline:** 32 °C supply, flow for 3 bar, plant 4 K below supply; where the CDU cannot move the
  load the supply floats up in 0.05 K steps until it can, as it does live.
* **MPC steady optimum:** for every hour, the cheapest point of a supply × flow grid (26–44 °C in
  1 K, 100–330 L/min in 10 L/min, plant 3 K below supply) that keeps 5 K of junction margin, a
  return below 58 °C, the pump within full speed and the CDU and plant within capacity. This is the
  operating point the MPC converges to when load and weather hold still; transients are left out.

## 9. Verification targets (backend/tests/test_physics.py)

* Steady state: rack, CDU, plant and whole-system energy balances close to < 0.1 %.
* Transient: $E_{IT} + E_{pump} - E_{rej} = \Delta U$ (stored energy) to < 0.1 % of throughput.
* ε-NTU: $0 < \varepsilon < 1$ over a property-based random sweep; monotone in NTU, anti-monotone in $C_r$.
* Monotonicity: higher flow → lower rack ΔT and lower junction temperature at constant load.
* Tray resolution: 18 equal trays reproduce the lumped rack to 10⁻⁶ K; tray outlets mix exactly to
  the return temperature; energy closes with uneven shares and a blocked plate.
* Manifolds (`tests/test_manifold.py`): flow conservation to 10⁻¹², each branch on its own curve,
  even split with ideal headers, the friction and momentum regimes, calibration against the lumped
  pressure drop, the blocked tray is the starved one.
* Booster: $\dot Q_{del} = \dot Q_{src} + W$ to 10⁻¹², the COP stays below Carnot and never falls as
  the source warms, the facility water is never cooled below its setpoint.
* Typical year (`tests/test_climate.py`): every monthly mean, daily range and mean RH matches its
  normal; RH within 0–100 %, wet bulb below dry bulb; seeded and reproducible.
* Annual (`tests/test_annual.py`): rejected heat equals the CDU duty at every feasible point, the MPC
  keeps ≥ 5 K all year with no unmet hours, monthly sums equal the totals.
