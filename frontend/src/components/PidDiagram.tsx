import { useId, useState, type CSSProperties, type ReactNode } from "react";

import { fixed, signed } from "../lib/format";
import { coolantColor, JUNCTION_MAX_C, JUNCTION_MIN_C, junctionColor } from "../lib/thermal";
import type { ControllerId, Environment, Telemetry } from "../lib/types";

type Point = [number, number];

const COMPONENT_FILL = "#1c2229";
const COMPONENT_STROKE = "#4a5563";
const WARNING = "#e9a93a";
const CRITICAL = "#ec5b5b";
const NOMINAL_FLOW_LPM = 230;

function roundedPath(points: Point[], radius = 12): string {
  let d = `M${points[0][0]} ${points[0][1]}`;
  for (let i = 1; i < points.length - 1; i += 1) {
    const [x0, y0] = points[i - 1];
    const [x1, y1] = points[i];
    const [x2, y2] = points[i + 1];
    const inLength = Math.hypot(x1 - x0, y1 - y0);
    const outLength = Math.hypot(x2 - x1, y2 - y1);
    const r = Math.min(radius, inLength / 2, outLength / 2);
    const ax = x1 + ((x0 - x1) * r) / inLength;
    const ay = y1 + ((y0 - y1) * r) / inLength;
    const bx = x1 + ((x2 - x1) * r) / outLength;
    const by = y1 + ((y2 - y1) * r) / outLength;
    d += ` L${ax} ${ay} Q${x1} ${y1} ${bx} ${by}`;
  }
  const [lx, ly] = points[points.length - 1];
  return `${d} L${lx} ${ly}`;
}

interface PipeProps {
  points: Point[];
  temperature: number;
  width?: number;
  flowPeriodS?: number;
  dashed?: boolean;
}

function Pipe({ points, temperature, width = 9, flowPeriodS, dashed = false }: PipeProps) {
  const d = roundedPath(points);
  const motion = { "--flow-period": `${flowPeriodS ?? 1.2}s` } as CSSProperties;
  return (
    <g>
      <path d={d} fill="none" stroke="#141a20" strokeWidth={width + 4} strokeLinecap="round" />
      <path
        d={d}
        fill="none"
        stroke={coolantColor(temperature)}
        strokeWidth={width}
        strokeLinecap="round"
        strokeDasharray={dashed ? "6 6" : undefined}
      />
      {flowPeriodS !== undefined && (
        <path
          d={d}
          fill="none"
          stroke="rgba(255,255,255,0.42)"
          strokeWidth={Math.max(width - 6, 2)}
          strokeLinecap="round"
          className="coolant-flow"
          style={motion}
        />
      )}
    </g>
  );
}

interface TagProps {
  x: number;
  y: number;
  lines: ReactNode[];
  anchor?: "start" | "middle" | "end";
}

function Tag({ x, y, lines, anchor = "start" }: TagProps) {
  return (
    <text x={x} y={y} textAnchor={anchor} className="readout" fontSize={12.5} fill="#dce2e9">
      {lines.map((line, index) => (
        <tspan key={index} x={x} dy={index === 0 ? 0 : 16} fill={index === 0 ? "#dce2e9" : "#8d98a6"}>
          {line}
        </tspan>
      ))}
    </text>
  );
}

function Title({ x, y, children, anchor = "middle" }: { x: number; y: number; children: ReactNode; anchor?: "start" | "middle" }) {
  return (
    <text x={x} y={y} textAnchor={anchor} fontSize={13} fontWeight={600} fill="#dce2e9">
      {children}
    </text>
  );
}

function Fan({ cx, cy, spinning }: { cx: number; cy: number; spinning: boolean }) {
  return (
    <g transform={`translate(${cx} ${cy})`}>
      <circle r={13} fill={COMPONENT_FILL} stroke={COMPONENT_STROKE} />
      <g className={spinning ? "fan-blades" : undefined}>
        {[0, 120, 240].map((angle) => (
          <path key={angle} d="M0 0 C 3 -4, 3 -9, 0 -11 C -3 -9, -3 -4, 0 0" fill="#8d98a6"
                transform={`rotate(${angle})`} />
        ))}
      </g>
    </g>
  );
}

// rack heat map geometry: tray 1 sits at the bottom, like the trays in a real rack
const TRAY_TOP_Y = 84;
const TRAY_PITCH = 14;
const CELL_W = 21;
const CELL_H = 11;
const CELL_GAP = 2;
const PACKAGES_PER_TRAY = 4;
const FLOW_BAR_X = 138;
const FLOW_BAR_W = 46;
// a tray at the mean flow fills 80 % of its bar, so a starved tray reads at a glance
const FLOW_BAR_FULL_SHARE = 1.25;
const LABELLED_TRAYS = new Set([1, 6, 12, 18]);

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

function trayY(index: number, count: number): number {
  return TRAY_TOP_Y + (count - 1 - index) * TRAY_PITCH;
}

interface RackHeatMapProps {
  t: Telemetry;
  hovered: number | null;
  onHover: (tray: number | null) => void;
}

function RackHeatMap({ t, hovered, onHover }: RackHeatMapProps) {
  const count = t.tray_t_chip.length;
  const meanFlow = t.tray_flow_lpm.reduce((sum, value) => sum + value, 0) / Math.max(count, 1);
  const meanTickX = FLOW_BAR_X + FLOW_BAR_W / FLOW_BAR_FULL_SHARE;
  return (
    <g>
      <line x1={meanTickX} x2={meanTickX} y1={TRAY_TOP_Y - 3} y2={trayY(0, count) + CELL_H + 3}
            stroke="#3a4450" strokeDasharray="2 2" />
      {t.tray_t_chip.map((temperature, index) => {
        const tray = index + 1;
        const y = trayY(index, count);
        const throttled = t.tray_throttle[index] < 0.999;
        const hotSpot = tray === t.hottest_tray && t.hotspot_k > 5;
        const outline = throttled ? CRITICAL : hotSpot ? WARNING : hovered === tray ? "#dce2e9" : undefined;
        const share = t.tray_flow_lpm[index] / Math.max(meanFlow, 1e-6);
        return (
          <g
            key={tray}
            tabIndex={0}
            role="img"
            aria-label={`Tray ${tray}: junction ${fixed(temperature)} degrees, flow ${fixed(t.tray_flow_lpm[index])} `
              + "litres per minute"}
            onMouseEnter={() => onHover(tray)}
            onMouseLeave={() => onHover(null)}
            onFocus={() => onHover(tray)}
            onBlur={() => onHover(null)}
            className="outline-none"
          >
            {/* hit target larger than the marks */}
            <rect x={26} y={y - 1.5} width={164} height={TRAY_PITCH} fill="transparent" />
            {LABELLED_TRAYS.has(tray) && (
              <text x={37} y={y + 9} textAnchor="end" className="readout" fontSize={9} fill="#8d98a6">{tray}</text>
            )}
            {Array.from({ length: PACKAGES_PER_TRAY }, (_, k) => (
              <rect key={k} x={40 + k * (CELL_W + CELL_GAP)} y={y} width={CELL_W} height={CELL_H} rx={2}
                    fill={junctionColor(temperature)} />
            ))}
            <rect x={FLOW_BAR_X} y={y + 3} height={5} rx={2} fill="#7f8b99"
                  width={FLOW_BAR_W * Math.min(share / FLOW_BAR_FULL_SHARE, 1)} />
            {outline && (
              <rect x={38} y={y - 2} width={PACKAGES_PER_TRAY * (CELL_W + CELL_GAP) + 2} height={CELL_H + 4} rx={3}
                    fill="none" stroke={outline} strokeWidth={1.5} />
            )}
          </g>
        );
      })}
    </g>
  );
}

function TrayTooltip({ t, tray }: { t: Telemetry; tray: number }) {
  const index = tray - 1;
  const count = t.tray_t_chip.length;
  const meanFlow = t.tray_flow_lpm.reduce((sum, value) => sum + value, 0) / Math.max(count, 1);
  const throttle = t.tray_throttle[index];
  const lines = [
    `Tray ${tray} of ${count}, ${PACKAGES_PER_TRAY} accelerators`,
    `Junction ${fixed(t.tray_t_chip[index])} °C, ${signed(t.tray_t_chip[index] - median(t.tray_t_chip))} K vs median`,
    `Coolant out ${fixed(t.tray_t_out[index])} °C`,
    `Flow ${fixed(t.tray_flow_lpm[index])} L/min, ${fixed((100 * t.tray_flow_lpm[index]) / meanFlow, 0)} % of mean`,
    throttle < 0.999 ? `Throttled to ${fixed(throttle * 100, 0)} % power` : "Full power",
  ];
  const height = 14 + lines.length * 16;
  const y = Math.min(Math.max(trayY(index, count) - height / 2, 30), 470 - height - 4);
  return (
    <g pointerEvents="none">
      <rect x={210} y={y} width={262} height={height} rx={6} fill="#10151a" stroke="#4a5563" />
      <text x={222} y={y + 20} className="readout" fontSize={12} fill="#dce2e9">
        {lines.map((line, i) => (
          <tspan key={i} x={222} dy={i === 0 ? 0 : 16} fill={i === 0 ? "#dce2e9" : "#aeb7c2"}>{line}</tspan>
        ))}
      </text>
    </g>
  );
}

interface PidDiagramProps {
  telemetry: Telemetry;
  env: Environment;
  controller: ControllerId;
}

export function PidDiagram({ telemetry: t, env, controller }: PidDiagramProps) {
  const [hoveredTray, setHoveredTray] = useState<number | null>(null);
  const gradientId = useId();
  const throttledTrays = t.tray_throttle.filter((value) => value < 0.999).length;
  const throttling = throttledTrays > 0;
  const lowMargin = t.margin_k < 5;
  const hotSpot = t.hotspot_k > 5;
  const tcsPeriod = Math.min(Math.max((1.4 * NOMINAL_FLOW_LPM) / Math.max(t.flow_lpm, 1), 0.35), 6);
  const hxBranchPeriod = Math.min(Math.max(1.2 / Math.max(t.valve, 0.05), 0.5), 8);
  const bypassPeriod = Math.min(Math.max(1.2 / Math.max(1 - t.valve, 0.05), 0.5), 8);

  return (
    <svg
      viewBox="0 0 1000 470"
      role="img"
      aria-label={`Piping and instrumentation diagram for the ${controller === "mpc" ? "MPC" : "baseline"} controller: `
        + `junction ${fixed(t.t_chip)} degrees, supply ${fixed(t.t_supply)}, return ${fixed(t.t_return)}, `
        + `flow ${fixed(t.flow_lpm, 0)} litres per minute`}
      className="h-auto w-full min-w-[720px]"
    >
      {/* rack-side loop */}
      <Pipe points={[[202, 110], [420, 110], [420, 140], [440, 140]]} temperature={t.t_return} flowPeriodS={tcsPeriod} />
      <Pipe points={[[440, 340], [420, 340], [420, 400], [202, 400]]} temperature={t.t_supply} flowPeriodS={tcsPeriod} />

      {/* facility loop */}
      <Pipe points={[[536, 140], [566, 140], [566, 110], [660, 110]]} temperature={t.t_facility_return} width={8}
            flowPeriodS={hxBranchPeriod} />
      <Pipe points={[[740, 110], [776, 110]]} temperature={t.t_after_dh} width={8} flowPeriodS={1.2} />
      <Pipe points={[[886, 110], [930, 110], [930, 222]]} temperature={t.t_after_dry} width={8} flowPeriodS={1.2} />
      <Pipe points={[[930, 318], [930, 400], [620, 400]]} temperature={t.t_plant_out} width={8} flowPeriodS={1.2} />
      <Pipe points={[[620, 400], [566, 400], [566, 340], [536, 340]]} temperature={t.t_facility} width={8}
            flowPeriodS={hxBranchPeriod} />
      <Pipe points={[[596, 400], [596, 110]]} temperature={t.t_facility} width={4} dashed flowPeriodS={bypassPeriod} />

      {/* GPU rack */}
      <rect x={24} y={46} width={178} height={388} rx={8} fill={COMPONENT_FILL} stroke={COMPONENT_STROKE} />
      <Title x={40} y={72} anchor="start">GPU rack</Title>
      <text x={186} y={72} textAnchor="end" fontSize={12} fill="#8d98a6">18 trays × 4</text>
      <RackHeatMap t={t} hovered={hoveredTray} onHover={setHoveredTray} />
      <rect x={40} y={340} width={PACKAGES_PER_TRAY * (CELL_W + CELL_GAP) - CELL_GAP} height={4} rx={2}
            fill={`url(#${gradientId})`} />
      <text x={40} y={354} className="readout" fontSize={9} fill="#8d98a6">{JUNCTION_MIN_C}</text>
      <text x={130} y={354} textAnchor="end" className="readout" fontSize={9} fill="#8d98a6">{JUNCTION_MAX_C} °C</text>
      <text x={FLOW_BAR_X} y={354} fontSize={9} fill="#8d98a6">tray flow</text>
      <text x={40} y={374} className="readout" fontSize={20} fontWeight={600} fill="#dce2e9">
        {fixed(t.t_chip)} °C
      </text>
      <text x={186} y={374} textAnchor="end" fontSize={11.5} fill="#8d98a6">hottest, tray {t.hottest_tray}</text>
      <text x={40} y={393} fontSize={12} fill={throttling ? CRITICAL : lowMargin || hotSpot ? WARNING : "#8d98a6"}>
        {throttling
          ? `${throttledTrays === 1 ? `Tray ${t.hottest_tray}` : `${throttledTrays} trays`} throttling`
          : `${hotSpot ? "Hot spot, " : ""}${fixed(t.margin_k)} K to throttle`}
      </text>
      <text x={40} y={412} className="readout" fontSize={12} fill="#8d98a6">
        IT {fixed(t.it_kw)} kW, spread {fixed(t.flow_spread_pct)} %
      </text>

      {/* pump */}
      <g transform="translate(350 400)">
        <circle r={19} fill={COMPONENT_FILL} stroke={COMPONENT_STROKE} strokeWidth={1.5} />
        <path d="M8 0 L-6 -8 L-6 8 Z" fill="#8d98a6" transform="rotate(180)" />
      </g>
      <Tag x={350} y={440} anchor="middle"
           lines={[`${fixed(t.flow_lpm, 0)} L/min at ${fixed(t.dp_bar, 2)} bar`,
                   `VFD pump ${fixed(t.pump_speed * 100, 0)} % speed, ${fixed(t.pump_kw, 2)} kW`]} />

      {/* coolant readouts */}
      <Tag x={232} y={96} lines={[`Return ${fixed(t.t_return)} °C`]} />
      <Tag x={214} y={376} lines={[`Supply ${fixed(t.t_supply)} °C`, `setpoint ${fixed(t.t_supply_sp)} °C`]} />

      {/* CDU heat exchanger */}
      <Title x={488} y={106}>CDU plate HX</Title>
      <rect x={440} y={118} width={96} height={244} rx={6} fill={COMPONENT_FILL} stroke={COMPONENT_STROKE} />
      {Array.from({ length: 9 }, (_, i) => (
        <path key={i} d={`M452 ${142 + i * 22} l12 -8 l12 8 l12 -8 l12 8 l12 -8 l12 8`} fill="none" stroke="#3a4450" />
      ))}
      <Tag x={488} y={384} anchor="middle" lines={[`${fixed(t.q_hx_kw)} kW`, `ε ${fixed(t.eps_hx, 2)}`]} />

      {/* control valve on the HX branch */}
      <g transform="translate(566 372) rotate(90)">
        <path d="M-10 -8 L10 8 L10 -8 L-10 8 Z" fill={COMPONENT_FILL} stroke="#8d98a6" strokeWidth={1.5} />
      </g>
      <Tag x={608} y={366} lines={[`Valve ${fixed(t.valve * 100, 0)} % open`, "bypass dashed"]} />

      {/* facility return / supply readouts */}
      <Tag x={572} y={80} lines={["Facility return", `${fixed(t.t_facility_return)} °C`]} />
      <Tag x={700} y={430} lines={[`Facility supply ${fixed(t.t_facility)} °C`, `plant setpoint ${fixed(t.t_plant_sp)} °C`]} />

      {/* district heating recovery */}
      <Title x={700} y={52}>District heating</Title>
      <rect x={660} y={88} width={80} height={44} rx={6} fill={COMPONENT_FILL} stroke={COMPONENT_STROKE} />
      <path d="M676 102 h48 M676 110 h48 M676 118 h48" stroke="#3a4450" />
      <path d="M700 84 V66" stroke={coolantColor(50)} strokeWidth={3} markerEnd="url(#arrow)" />
      <Tag x={700} y={160} anchor="middle"
           lines={t.dh_mode === "booster"
             ? [`${fixed(t.dh_kw)} kW sold at 70 °C`, `HP ${fixed(t.heat_pump_kw)} kW, COP ${fixed(t.heat_pump_cop)}`,
                `demand ${fixed(t.dh_demand_kw, 0)} kW`]
             : [`${fixed(t.dh_kw)} kW sold`, `demand ${fixed(t.dh_demand_kw, 0)} kW`]} />

      {/* dry cooler */}
      <Title x={831} y={44}>Dry cooler</Title>
      <rect x={776} y={86} width={110} height={48} rx={6} fill={COMPONENT_FILL}
            stroke={t.adiabatic ? "#8d98a6" : COMPONENT_STROKE} />
      <Fan cx={801} cy={68} spinning={t.fan_kw > 0.05} />
      <Fan cx={831} cy={68} spinning={t.fan_kw > 0.05} />
      <Fan cx={861} cy={68} spinning={t.fan_kw > 0.05} />
      <Tag x={831} y={160} anchor="middle"
           lines={[`${fixed(t.dry_cooler_kw)} kW, fans ${fixed(t.fan_kw, 2)} kW`,
                   t.adiabatic ? `spray on, ${fixed(t.water_l_h, 0)} L/h water` : "dry mode"]} />

      {/* trim chiller */}
      <rect x={890} y={222} width={80} height={96} rx={6} fill={COMPONENT_FILL}
            stroke={t.chiller_saturated ? CRITICAL : COMPONENT_STROKE} strokeWidth={t.chiller_saturated ? 2 : 1} />
      <text x={930} y={244} textAnchor="middle" fontSize={12} fontWeight={600} fill="#dce2e9">Trim chiller</text>
      <text x={930} y={268} textAnchor="middle" className="readout" fontSize={14} fill="#dce2e9">
        {fixed(t.chiller_kw_th)} kW
      </text>
      <text x={930} y={287} textAnchor="middle" className="readout" fontSize={12} fill="#8d98a6">
        {t.chiller_kw_th > 0.05 ? `COP ${fixed(t.chiller_cop)}` : "idle"}
      </text>
      {t.chiller_saturated && (
        <text x={930} y={306} textAnchor="middle" fontSize={11.5} fill={CRITICAL}>at capacity</text>
      )}

      {/* ambient */}
      <text x={996} y={22} textAnchor="end" className="readout" fontSize={12} fill="#8d98a6">
        Outdoor {fixed(env.t_db_c)} °C, wet-bulb {fixed(env.t_wb_c)} °C, RH {fixed(env.rh_pct, 0)} %
      </text>

      {hoveredTray !== null && <TrayTooltip t={t} tray={hoveredTray} />}

      <defs>
        <linearGradient id={gradientId}>
          {[0, 0.5, 1].map((offset) => (
            <stop key={offset} offset={offset}
                  stopColor={junctionColor(JUNCTION_MIN_C + offset * (JUNCTION_MAX_C - JUNCTION_MIN_C))} />
          ))}
        </linearGradient>
        <marker id="arrow" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="5" markerHeight="5" orient="auto">
          <path d="M0 0 L10 5 L0 10 Z" fill={coolantColor(50)} />
        </marker>
      </defs>
    </svg>
  );
}
