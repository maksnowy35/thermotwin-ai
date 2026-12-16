import { Play } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";

import { api } from "../lib/api";
import { CHART_COLORS } from "../lib/echarts";
import { fixed } from "../lib/format";
import { coolantColor, SCALE_MAX_C, SCALE_MIN_C } from "../lib/thermal";
import type { SweepPoint, SweepResult } from "../lib/types";
import { EChart } from "./EChart";

const R_OPTIONS = [0.6, 0.75, 0.9, 1.0, 1.15, 1.3, 1.5];
const SUPPLY_OPTIONS = [28, 30, 32, 34, 36, 38, 40, 42, 44];
const FONT = '"Archivo Variable", ui-sans-serif, system-ui, sans-serif';

function flows(min: number, max: number, count: number): number[] {
  return Array.from({ length: count }, (_, i) => Math.round(min + ((max - min) * i) / (count - 1)));
}

function toggle(values: number[], value: number): number[] {
  return values.includes(value) ? values.filter((v) => v !== value) : [...values, value].sort((a, b) => a - b);
}

function Chip({ selected, label, onClick }: { selected: boolean; label: string; onClick: () => void }) {
  return (
    <button
      type="button"
      aria-pressed={selected}
      onClick={onClick}
      className={`readout rounded-md border px-2 py-1 text-[12.5px] ${
        selected ? "border-ink/70 bg-raised text-ink" : "border-line text-muted hover:border-muted"
      }`}
    >
      {label}
    </button>
  );
}

function describePoint(point: SweepPoint): string {
  return [
    `<b>${point.flow_lpm} L/min, cold plate R ×${point.r_scale}, supply ${point.supply_c} °C</b>`,
    `Peak junction ${point.peak_t_chip_c.toFixed(1)} °C`,
    `Cooling ${point.cooling_kw.toFixed(2)} kW (pump ${point.pump_kw.toFixed(2)} kW, Δp ${point.dp_bar.toFixed(2)} bar)`,
    point.feasible ? "Feasible" : "Infeasible: throttles or exceeds the pump",
  ].join("<br/>");
}

export function ParetoExplorer() {
  const [rScales, setRScales] = useState<number[]>([0.6, 0.75, 0.9, 1.0, 1.15, 1.3, 1.5]);
  const [supplies, setSupplies] = useState<number[]>([30, 34, 38, 42]);
  const [flowMin, setFlowMin] = useState(110);
  const [flowMax, setFlowMax] = useState(330);
  const [ambient, setAmbient] = useState(22);
  const [result, setResult] = useState<SweepResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const run = useCallback(async () => {
    if (rScales.length === 0 || supplies.length === 0) {
      setError("Pick at least one cold-plate resistance and one supply temperature.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      setResult(await api.sweep({ flows_lpm: flows(flowMin, flowMax, 12), r_scales: rScales, supply_temps_c: supplies,
                                  ambient_c: ambient }));
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : String(failure));
    } finally {
      setBusy(false);
    }
  }, [rScales, supplies, flowMin, flowMax, ambient]);

  // run the default sweep once so the tab opens with a result instead of an empty chart
  useEffect(() => void run(), []);

  const option = useMemo(() => {
    if (!result) return {};
    const front = result.frontier.map((i) => result.points[i]).sort((a, b) => a.cooling_kw - b.cooling_kw);
    const knee = result.knee !== null ? result.points[result.knee] : null;
    const bySupply = [...new Set(result.points.map((p) => p.supply_c))].sort((a, b) => a - b);
    // stretch the selected supply temperatures over the full cold-to-hot scale so neighbours stay distinguishable
    const span = Math.max(bySupply[bySupply.length - 1] - bySupply[0], 1);
    const supplyColor = (supply: number) => coolantColor(SCALE_MIN_C + ((supply - bySupply[0]) / span) * (SCALE_MAX_C - SCALE_MIN_C));
    return {
      animation: false,
      textStyle: { fontFamily: FONT, color: CHART_COLORS.text },
      grid: { left: 52, right: 24, top: 40, bottom: 48 },
      legend: { top: 4, left: 0, textStyle: { color: CHART_COLORS.text, fontSize: 11.5 } },
      tooltip: {
        trigger: "item",
        backgroundColor: CHART_COLORS.raised,
        borderColor: CHART_COLORS.axis,
        textStyle: { color: CHART_COLORS.ink, fontSize: 12, fontFamily: FONT },
        formatter: (params: { data: { point?: SweepPoint } }) => (params.data.point ? describePoint(params.data.point) : ""),
      },
      xAxis: {
        type: "value", scale: true, name: "Total cooling power, kW", nameLocation: "middle", nameGap: 30,
        axisLabel: { color: CHART_COLORS.text }, axisLine: { lineStyle: { color: CHART_COLORS.axis } },
        splitLine: { show: false },
      },
      yAxis: {
        type: "value", scale: true,
        axisLabel: { color: CHART_COLORS.text }, splitLine: { lineStyle: { color: CHART_COLORS.grid } },
      },
      series: [
        ...bySupply.map((supply) => ({
          name: `Supply ${supply} °C`,
          type: "scatter",
          symbolSize: 9,
          itemStyle: { color: supplyColor(supply) },
          data: result.points
            .filter((p) => p.supply_c === supply)
            .map((p) => ({
              value: [p.cooling_kw, p.peak_t_chip_c],
              point: p,
              itemStyle: p.feasible
                ? { color: supplyColor(supply), borderColor: CHART_COLORS.surface, borderWidth: 2 }
                : { color: "transparent", borderColor: supplyColor(supply), borderWidth: 1.5, opacity: 0.45 },
            })),
        })),
        {
          name: "Pareto front",
          type: "line",
          data: front.map((p) => ({ value: [p.cooling_kw, p.peak_t_chip_c], point: p })),
          lineStyle: { color: CHART_COLORS.ink, width: 2 },
          itemStyle: { color: CHART_COLORS.ink },
          symbol: "circle",
          symbolSize: 6,
          z: 5,
          markLine: {
            silent: true, symbol: "none",
            lineStyle: { color: CHART_COLORS.critical, type: "dashed", width: 1 },
            label: { formatter: "Throttle limit", color: CHART_COLORS.text, position: "insideEndTop" },
            data: [{ yAxis: result.t_limit_c }],
          },
          markPoint: knee
            ? {
                symbol: "circle", symbolSize: 16,
                itemStyle: { color: "transparent", borderColor: CHART_COLORS.ink, borderWidth: 2 },
                label: { formatter: "Knee", position: "right", color: CHART_COLORS.ink, fontSize: 12 },
                data: [{ coord: [knee.cooling_kw, knee.peak_t_chip_c] }],
              }
            : undefined,
        },
      ],
    };
  }, [result]);

  const front = result ? result.frontier.map((i) => result.points[i]) : [];
  const knee = result && result.knee !== null ? result.points[result.knee] : null;

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)]">
      <section className="panel flex flex-col gap-4 p-4" aria-label="Sweep settings">
        <div>
          <h2 className="text-[15px] font-semibold">Design sweep</h2>
          <p className="text-[12.5px] text-muted">
            Every combination runs through the same 85 → 150 kW burst in one vectorised RK45 integration.
          </p>
        </div>
        <fieldset>
          <legend className="text-[13px] text-muted">Cold-plate thermal resistance, × nominal</legend>
          <div className="mt-2 flex flex-wrap gap-1.5">
            {R_OPTIONS.map((r) => (
              <Chip key={r} selected={rScales.includes(r)} label={`×${r}`} onClick={() => setRScales(toggle(rScales, r))} />
            ))}
          </div>
        </fieldset>
        <fieldset>
          <legend className="text-[13px] text-muted">Supply temperature, °C</legend>
          <div className="mt-2 flex flex-wrap gap-1.5">
            {SUPPLY_OPTIONS.map((s) => (
              <Chip key={s} selected={supplies.includes(s)} label={`${s}`} onClick={() => setSupplies(toggle(supplies, s))} />
            ))}
          </div>
        </fieldset>
        <label className="block text-[13px]">
          <span className="flex justify-between"><span className="text-muted">Flow range</span>
            <span className="readout">{flowMin}–{flowMax} L/min</span></span>
          <input type="range" className="slider mt-1" min={80} max={200} step={10} value={flowMin}
                 onChange={(e) => setFlowMin(Number(e.target.value))} aria-label="Minimum flow" />
          <input type="range" className="slider" min={220} max={360} step={10} value={flowMax}
                 onChange={(e) => setFlowMax(Number(e.target.value))} aria-label="Maximum flow" />
        </label>
        <label className="block text-[13px]">
          <span className="flex justify-between"><span className="text-muted">Outdoor temperature</span>
            <span className="readout">{ambient} °C</span></span>
          <input type="range" className="slider mt-1" min={-10} max={40} step={1} value={ambient}
                 onChange={(e) => setAmbient(Number(e.target.value))} />
        </label>
        <button type="button" onClick={() => void run()} disabled={busy}
                className="inline-flex items-center justify-center gap-2 rounded-lg bg-ink px-3 py-2 font-medium text-graphite disabled:opacity-50">
          <Play size={15} /> {busy ? "Running sweep…" : "Run sweep"}
        </button>
        {error && <p className="text-[13px] text-critical">{error}</p>}
      </section>

      <div className="flex min-w-0 flex-col gap-4">
        <figure className="panel m-0 p-3">
          <figcaption className="px-1">
            <h3 className="text-[14px] font-semibold">Peak junction temperature (°C) vs total cooling power (kW)</h3>
            <p className="text-[12.5px] text-muted">
              {result
                ? `${result.n_points} designs in ${fixed(result.compute_s * 1000, 0)} ms. Hollow markers throttle or need more head than the pump has.`
                : "Running the default sweep…"}
            </p>
          </figcaption>
          <EChart option={option} height={420} label="Scatter plot of design points with the Pareto front of peak junction temperature against cooling power" />
        </figure>

        {knee && (
          <section className="panel p-4" aria-label="Pareto front">
            <p className="text-[13.5px]">
              The knee of the front is <strong className="font-semibold">{knee.flow_lpm} L/min</strong> with a cold plate at{" "}
              <strong className="font-semibold">×{knee.r_scale}</strong> nominal resistance and a{" "}
              <strong className="font-semibold">{knee.supply_c} °C</strong> supply: {fixed(knee.peak_t_chip_c)} °C peak junction
              for {fixed(knee.cooling_kw, 2)} kW of cooling power.
            </p>
            <div className="mt-3 overflow-x-auto">
              <table className="w-full text-[12.5px]">
                <thead className="text-left text-muted">
                  <tr><th className="py-1 font-normal">Flow</th><th className="font-normal">R scale</th><th className="font-normal">Supply</th>
                    <th className="font-normal">Peak junction</th><th className="font-normal">Cooling</th><th className="font-normal">Δp</th></tr>
                </thead>
                <tbody className="readout">
                  {front.slice(0, 10).map((p, i) => (
                    <tr key={i} className="border-t border-line/70">
                      <td className="py-1">{p.flow_lpm} L/min</td><td>×{p.r_scale}</td><td>{p.supply_c} °C</td>
                      <td>{fixed(p.peak_t_chip_c)} °C</td><td>{fixed(p.cooling_kw, 2)} kW</td><td>{fixed(p.dp_bar, 2)} bar</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}
      </div>
    </div>
  );
}
