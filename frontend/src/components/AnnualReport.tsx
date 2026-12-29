import { useEffect, useMemo, useRef, useState } from "react";

import { api } from "../lib/api";
import { CHART_COLORS } from "../lib/echarts";
import { fixed, signed } from "../lib/format";
import type { AnnualPolicy, AnnualResult, AnnualTotals, ControllerId, DhMode } from "../lib/types";
import { EChart } from "./EChart";
import { DH_MODE_OPTIONS, SegmentedChoice } from "./SegmentedChoice";

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const FONT = '"Archivo Variable", ui-sans-serif, system-ui, sans-serif';
const SERIES: { id: ControllerId; name: string; color: string }[] = [
  { id: "baseline", name: "Baseline", color: CHART_COLORS.baseline },
  { id: "mpc", name: "MPC", color: CHART_COLORS.mpc },
];

interface TotalsRow {
  label: string;
  unit: string;
  digits: number;
  value: (totals: AnnualTotals) => number;
  showPercent?: boolean;
  boosterOnly?: boolean;
}

const TOTAL_ROWS: TotalsRow[] = [
  { label: "Cooling electricity", unit: "MWh", digits: 1, value: (t) => t.cooling_mwh, showPercent: true },
  { label: "pPUE", unit: "", digits: 3, value: (t) => t.ppue },
  { label: "Heat sold", unit: "MWh", digits: 0, value: (t) => t.heat_sold_mwh, showPercent: true },
  { label: "Heat-pump electricity", unit: "MWh", digits: 1, value: (t) => t.heat_pump_mwh, boosterOnly: true },
  { label: "Energy reuse effectiveness", unit: "", digits: 3, value: (t) => t.ere },
  { label: "Spray water", unit: "m³", digits: 1, value: (t) => t.water_m3 },
  { label: "Net energy cost", unit: "k$", digits: 1, value: (t) => t.cost_k },
  { label: "CO₂ after heat credit", unit: "t", digits: 0, value: (t) => t.co2_t },
  { label: "Lowest margin to throttling", unit: "K", digits: 1, value: (t) => t.min_margin_k },
];

const tooltipStyle = {
  backgroundColor: CHART_COLORS.raised,
  borderColor: CHART_COLORS.axis,
  textStyle: { color: CHART_COLORS.ink, fontSize: 12, fontFamily: FONT },
};

const legendStyle = { top: 4, left: 0, textStyle: { color: CHART_COLORS.text, fontSize: 11.5 } };

const valueAxis = {
  type: "value" as const,
  axisLabel: { color: CHART_COLORS.text, fontSize: 11 },
  splitLine: { lineStyle: { color: CHART_COLORS.grid } },
};

function monthlyBars(result: AnnualResult, key: "cooling_mwh" | "heat_sold_mwh", unit: string, digits: number) {
  return {
    animation: false,
    textStyle: { fontFamily: FONT, color: CHART_COLORS.text },
    grid: { left: 44, right: 12, top: 34, bottom: 26 },
    legend: { ...legendStyle, itemWidth: 10, itemHeight: 10, icon: "roundRect" },
    tooltip: {
      ...tooltipStyle,
      trigger: "axis",
      axisPointer: { type: "shadow", shadowStyle: { color: "rgba(141, 152, 166, 0.08)" } },
      valueFormatter: (value: unknown) => (typeof value === "number" ? `${value.toFixed(digits)} ${unit}` : "–"),
    },
    xAxis: {
      type: "category",
      data: MONTHS,
      axisTick: { show: false },
      axisLine: { lineStyle: { color: CHART_COLORS.axis } },
      axisLabel: { color: CHART_COLORS.text, fontSize: 11 },
    },
    yAxis: valueAxis,
    series: SERIES.map((series) => ({
      name: series.name,
      type: "bar",
      data: result[series.id].monthly[key],
      barMaxWidth: 14,
      barGap: "15%",
      itemStyle: { color: series.color, borderRadius: [4, 4, 0, 0] },
    })),
  };
}

function dayLabels(daysInMonth: number[]): { labels: string[]; monthStarts: Set<number> } {
  const labels: string[] = [];
  const monthStarts = new Set<number>();
  daysInMonth.forEach((days, month) => {
    monthStarts.add(labels.length);
    for (let day = 1; day <= days; day += 1) labels.push(`${day} ${MONTHS[month]}`);
  });
  return { labels, monthStarts };
}

function outdoorLine(result: AnnualResult) {
  const { labels, monthStarts } = dayLabels(result.days_in_month);
  const atMonthStart = (index: number) => monthStarts.has(index);
  return {
    animation: false,
    textStyle: { fontFamily: FONT, color: CHART_COLORS.text },
    grid: { left: 44, right: 16, top: 14, bottom: 26 },
    tooltip: {
      ...tooltipStyle,
      trigger: "axis",
      axisPointer: { type: "line", lineStyle: { color: CHART_COLORS.text, width: 1 } },
      valueFormatter: (value: unknown) => (typeof value === "number" ? `${value.toFixed(1)} °C` : "–"),
    },
    xAxis: {
      type: "category",
      data: labels,
      boundaryGap: false,
      axisTick: { interval: atMonthStart, lineStyle: { color: CHART_COLORS.axis } },
      axisLine: { lineStyle: { color: CHART_COLORS.axis } },
      axisLabel: { interval: atMonthStart, color: CHART_COLORS.text, fontSize: 11, formatter: (value: string) => value.split(" ")[1] },
    },
    yAxis: valueAxis,
    series: [{
      name: "Outdoor air",
      type: "line",
      data: result.climate.daily_mean_c,
      showSymbol: false,
      lineStyle: { width: 2, color: CHART_COLORS.text },
      itemStyle: { color: CHART_COLORS.text },
      emphasis: { disabled: true },
    }],
  };
}

interface AxisTooltipItem {
  marker: string;
  seriesName: string;
  value: [number, number];
}

function supplyDurationCurve(result: AnnualResult) {
  return {
    animation: false,
    textStyle: { fontFamily: FONT, color: CHART_COLORS.text },
    grid: { left: 44, right: 16, top: 34, bottom: 46 },
    legend: { ...legendStyle, itemWidth: 14, itemHeight: 3, icon: "rect" },
    tooltip: {
      ...tooltipStyle,
      trigger: "axis",
      axisPointer: { type: "line", lineStyle: { color: CHART_COLORS.text, width: 1 } },
      formatter: (items: AxisTooltipItem[]) => [
        `Warmest ${Math.round(items[0].value[0]).toLocaleString("en-US")} h of the year`,
        ...items.map((item) => `${item.marker}${item.seriesName} at or above ${item.value[1].toFixed(1)} °C`),
      ].join("<br/>"),
    },
    xAxis: {
      type: "value",
      min: 0,
      max: 8760,
      interval: 2000,
      name: "Hours of the year, warmest first",
      nameLocation: "middle",
      nameGap: 28,
      nameTextStyle: { color: CHART_COLORS.text, fontSize: 11.5 },
      axisLabel: {
        color: CHART_COLORS.text, fontSize: 11, showMaxLabel: false, formatter: (value: number) => value.toLocaleString("en-US"),
      },
      axisLine: { lineStyle: { color: CHART_COLORS.axis } },
      splitLine: { show: false },
    },
    yAxis: { ...valueAxis, scale: true },
    series: SERIES.map((series) => ({
      name: series.name,
      type: "line",
      data: result[series.id].supply_duration_c.map((value, i) => [i * 24, value]),
      showSymbol: false,
      lineStyle: { width: 2, color: series.color },
      itemStyle: { color: series.color },
      emphasis: { disabled: true },
    })),
  };
}

function meanSupply(policy: AnnualPolicy): number {
  return policy.daily.supply_c.reduce((sum, value) => sum + value, 0) / policy.daily.supply_c.length;
}

function TotalsTable({ result }: { result: AnnualResult }) {
  const rows = TOTAL_ROWS.filter((row) => !row.boosterOnly || result.spec.dh_mode === "booster");
  return (
    <table className="w-full border-collapse text-[13px]">
      <thead>
        <tr className="text-left">
          <th className="pb-2 font-normal" scope="col"><span className="sr-only">Metric</span></th>
          {SERIES.map((series) => (
            <th key={series.id} className="pb-2 text-right font-normal" scope="col">
              <span className="inline-flex items-center gap-1.5 text-[12.5px] text-muted">
                <span className="inline-block h-[3px] w-3.5 rounded-full" style={{ background: series.color }} aria-hidden />
                {series.name}
              </span>
            </th>
          ))}
          <th className="pb-2 text-right text-[12.5px] font-normal text-muted" scope="col">Δ</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((row) => {
          const base = row.value(result.baseline.totals);
          const mpc = row.value(result.mpc.totals);
          const delta = mpc - base;
          const deltaText = row.showPercent && base !== 0 ? `${signed((100 * delta) / base, 0)} %` : signed(delta, row.digits);
          return (
            <tr key={row.label} className="border-t border-line/70">
              <th scope="row" className="py-1.5 text-left font-normal text-muted">
                {row.label}
                {row.unit && <span className="text-faint"> {row.unit}</span>}
              </th>
              <td className="readout py-1.5 text-right">{fixed(base, row.digits)}</td>
              <td className="readout py-1.5 text-right">{fixed(mpc, row.digits)}</td>
              <td className="readout py-1.5 text-right text-muted">{deltaText}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

function Headline({ result }: { result: AnnualResult }) {
  const base = result.baseline.totals;
  const mpc = result.mpc.totals;
  const heatDelta = mpc.heat_sold_mwh - base.heat_sold_mwh;
  const heatPumpDelta = mpc.heat_pump_mwh - base.heat_pump_mwh;
  return (
    <div>
      <p className="readout text-[22px] font-semibold leading-tight">
        {fixed(result.summary.cooling_energy_saving_pct, 0)} % less cooling electricity
      </p>
      <p className="readout mt-1.5 text-[13px] text-muted">
        {fixed(base.cooling_mwh, 1)} MWh baseline, {fixed(mpc.cooling_mwh, 1)} MWh MPC over the year;{" "}
        {fixed(result.summary.cost_saving_k, 1)} k$ and {fixed(result.summary.co2_saving_t, 0)} t CO₂ saved;{" "}
        {fixed(Math.abs(heatDelta), 0)} MWh {heatDelta >= 0 ? "more" : "less"} heat sold
        {result.spec.dh_mode === "booster" && (
          <>, {fixed(Math.abs(heatPumpDelta), 0)} MWh {heatPumpDelta <= 0 ? "less" : "more"} heat-pump electricity</>
        )}
        .
      </p>
    </div>
  );
}

function Breakdown({ result }: { result: AnnualResult }) {
  const base = result.baseline.totals;
  const mpc = result.mpc.totals;
  const rows: [string, string][] = [
    ["Pumps, rack loop and facility water", `${fixed(base.pump_mwh, 1)} / ${fixed(mpc.pump_mwh, 1)} MWh`],
    ["Dry-cooler fans", `${fixed(base.fan_mwh, 1)} / ${fixed(mpc.fan_mwh, 1)} MWh`],
    ["Trim chiller running", `${base.chiller_hours} / ${mpc.chiller_hours} h`],
    ["Adiabatic spray running", `${base.adiabatic_hours} / ${mpc.adiabatic_hours} h`],
    ["Mean supply temperature", `${fixed(meanSupply(result.baseline))} / ${fixed(meanSupply(result.mpc))} °C`],
  ];
  return (
    <div>
      <p className="text-[12.5px] text-muted">Where the cooling electricity goes, baseline / MPC</p>
      <dl className="mt-1.5 grid grid-cols-[minmax(0,1fr)_auto] gap-x-4 text-[13px]">
        {rows.map(([label, value]) => (
          <div key={label} className="contents">
            <dt className="border-t border-line/70 py-1 text-muted">{label}</dt>
            <dd className="readout m-0 border-t border-line/70 py-1 text-right">{value}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

function MonthlyTable({ result }: { result: AnnualResult }) {
  return (
    <details className="panel p-4">
      <summary className="cursor-pointer text-[13.5px] font-medium">Monthly values as a table</summary>
      <div className="mt-3 overflow-x-auto">
        <table className="w-full min-w-[560px] text-[12.5px]">
          <thead className="text-left text-muted">
            <tr>
              <th className="py-1 font-normal" scope="col">Month</th>
              <th className="font-normal" scope="col">Outdoor mean</th>
              <th className="font-normal" scope="col">Cooling, baseline / MPC</th>
              <th className="font-normal" scope="col">Heat sold, baseline / MPC</th>
              <th className="font-normal" scope="col">Net cost, baseline / MPC</th>
            </tr>
          </thead>
          <tbody className="readout">
            {MONTHS.map((month, i) => (
              <tr key={month} className="border-t border-line/70">
                <th scope="row" className="py-1 text-left font-normal">{month}</th>
                <td>{fixed(result.climate.monthly_mean_c[i])} °C</td>
                <td>{fixed(result.baseline.monthly.cooling_mwh[i], 2)} / {fixed(result.mpc.monthly.cooling_mwh[i], 2)} MWh</td>
                <td>{fixed(result.baseline.monthly.heat_sold_mwh[i], 1)} / {fixed(result.mpc.monthly.heat_sold_mwh[i], 1)} MWh</td>
                <td>{fixed(result.baseline.monthly.cost_k[i], 2)} / {fixed(result.mpc.monthly.cost_k[i], 2)} k$</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}

function durationCaption(result: AnnualResult): string {
  const base = result.baseline.totals;
  const mpc = result.mpc.totals;
  const pumpSaving = base.pump_mwh - mpc.pump_mwh;
  const otherSaving = base.fan_mwh + base.chiller_mwh - mpc.fan_mwh - mpc.chiller_mwh;
  const benefits = [
    pumpSaving > otherSaving ? "needs less flow, which is most of the saving" : "slows the dry-cooler fans",
    result.spec.dh_mode === "booster"
      ? "lets the heat pump lift the heat with less compressor work"
      : "leaves more of the heat warm enough for the network",
  ];
  return "The baseline holds 32 °C all year. The MPC runs the supply at its 44 °C limit and cools it only while a "
    + `training job needs the margin. Warmer water ${benefits.join(" and ")}.`;
}

export function AnnualReport() {
  const [mode, setMode] = useState<DhMode>("direct");
  const [trainingPct, setTrainingPct] = useState(40);
  const [result, setResult] = useState<AnnualResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const latestRequest = useRef(0);

  useEffect(() => {
    const requestId = ++latestRequest.current;
    // a slider drag sends one request; answers to superseded requests are dropped
    const timer = window.setTimeout(async () => {
      setBusy(true);
      setError(null);
      try {
        const next = await api.annual({ dh_mode: mode, training_share_pct: trainingPct });
        if (requestId === latestRequest.current) setResult(next);
      } catch (failure) {
        if (requestId === latestRequest.current) setError(failure instanceof Error ? failure.message : String(failure));
      } finally {
        if (requestId === latestRequest.current) setBusy(false);
      }
    }, 250);
    return () => window.clearTimeout(timer);
  }, [mode, trainingPct]);

  const coolingOption = useMemo(() => (result ? monthlyBars(result, "cooling_mwh", "MWh", 2) : {}), [result]);
  const heatOption = useMemo(() => (result ? monthlyBars(result, "heat_sold_mwh", "MWh", 1) : {}), [result]);
  const outdoorOption = useMemo(() => (result ? outdoorLine(result) : {}), [result]);
  const durationOption = useMemo(() => (result ? supplyDurationCurve(result) : {}), [result]);

  const heatCaption = mode === "booster"
    ? "Heat sold at 70 °C (recovered heat plus compressor work), MWh per month"
    : "Heat sold into the low-temperature network, MWh per month";

  return (
    <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)]">
      <section className="panel flex flex-col gap-4 p-4 lg:self-start" aria-label="Annual evaluation settings">
        <div>
          <h2 className="text-[15px] font-semibold">Typical year</h2>
          <p className="text-[12.5px] text-muted">
            All 8760 hours of a typical Warsaw year (1991–2020 climate normals), each at steady state. The baseline holds
            32 °C supply and 3 bar; the MPC column is the cheapest operating point that keeps 5 K of margin, which is where
            the controller settles for that hour&apos;s load and weather.
          </p>
        </div>
        <SegmentedChoice name="annual-dh-mode" legend="Heat recovery" options={DH_MODE_OPTIONS} value={mode} onChange={setMode} />
        <label className="block text-[13px]">
          <span className="flex justify-between">
            <span className="text-muted">Training jobs</span>
            <span className="readout">{trainingPct} % of hours</span>
          </span>
          <input type="range" className="slider mt-1" min={0} max={90} step={5} value={trainingPct}
                 onChange={(event) => setTrainingPct(Number(event.target.value))} />
        </label>
        <p className="text-[12.5px] text-muted">
          85 kW of inference with a small daily swing; training jobs run at 150 kW for 4 to 36 hours.
          {result && (
            <> This year has {result.training_hours.toLocaleString("en-US")} training hours and outdoor air from{" "}
              {fixed(result.climate.min_c)} to {fixed(result.climate.max_c)} °C.</>
          )}
        </p>
        <p className="text-[12.5px] text-muted" aria-live="polite">{busy ? "Computing the year…" : ""}</p>
        {error && <p className="text-[13px] text-critical">{error}</p>}
      </section>

      {!result ? (
        <section className="panel p-6 text-[13.5px] text-muted">{error ? "No result." : "Computing the typical year…"}</section>
      ) : (
        <div className={`flex min-w-0 flex-col gap-4 transition-opacity ${busy ? "opacity-60" : ""}`}>
          <section className="panel grid gap-5 p-4 xl:grid-cols-[minmax(0,0.8fr)_minmax(0,1fr)]" aria-label="Year totals">
            <div className="flex flex-col gap-3">
              <h2 className="text-[15px] font-semibold">Baseline vs MPC over a year</h2>
              <Headline result={result} />
              <Breakdown result={result} />
            </div>
            <TotalsTable result={result} />
          </section>

          <div className="grid gap-4 xl:grid-cols-2">
            <figure className="panel m-0 p-3">
              <figcaption className="px-1 text-[14px] font-semibold">Cooling electricity, MWh per month</figcaption>
              <EChart option={coolingOption} height={240}
                      label="Bar chart of monthly cooling electricity for the baseline and the MPC" />
            </figure>
            <figure className="panel m-0 p-3">
              <figcaption className="px-1 text-[14px] font-semibold">{heatCaption}</figcaption>
              <EChart option={heatOption} height={240} label="Bar chart of monthly heat sold for the baseline and the MPC" />
            </figure>
          </div>

          <div className="grid gap-4 xl:grid-cols-2">
            <figure className="panel m-0 p-3">
              <figcaption className="px-1">
                <h3 className="text-[14px] font-semibold">Outdoor air over the typical year, daily mean °C</h3>
                <p className="text-[12.5px] text-muted">
                  Built from Warsaw&apos;s 1991–2020 monthly normals with day-to-day weather swings. The hourly values
                  drive the dry cooler, the spray pads and the district-heating demand.
                </p>
              </figcaption>
              <EChart option={outdoorOption} height={230}
                      label="Line chart of the daily mean outdoor temperature over the typical year" />
            </figure>
            <figure className="panel m-0 p-3">
              <figcaption className="px-1">
                <h3 className="text-[14px] font-semibold">Supply temperature duration curve, °C</h3>
                <p className="text-[12.5px] text-muted">{durationCaption(result)}</p>
              </figcaption>
              <EChart option={durationOption} height={230}
                      label="Duration curve of the coolant supply temperature for the baseline and the MPC" />
            </figure>
          </div>

          <MonthlyTable result={result} />
        </div>
      )}
    </div>
  );
}
