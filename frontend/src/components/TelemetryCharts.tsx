import type { EChartsCoreOption } from "echarts/core";
import { useMemo } from "react";

import { CHART_COLORS, chartFrame, lineSeries } from "../lib/echarts";
import type { CompactFrame, ControllerId, HistoryKey, MpcPlan } from "../lib/types";
import { EChart } from "./EChart";

type Points = [number, number][];
const GROUP = "telemetry";
const CHART_HEIGHT = 210;

function extract(history: CompactFrame[], controller: ControllerId, key: HistoryKey): Points {
  return history.map((frame) => [frame.t_s, Number(frame.plants[controller][key])]);
}

function xRange(history: CompactFrame[], plan?: MpcPlan) {
  if (history.length === 0) return {};
  const min = history[0].t_s;
  const last = history[history.length - 1].t_s;
  const max = plan ? Math.max(last, plan.solved_at_s + plan.horizon_s[plan.horizon_s.length - 1]) : last;
  return { min, max: Math.max(max, min + 60) };
}

interface ChartCardProps {
  title: string;
  description: string;
  option: EChartsCoreOption;
  label: string;
}

function ChartCard({ title, description, option, label }: ChartCardProps) {
  return (
    <figure className="panel m-0 flex flex-col p-3">
      <figcaption className="px-1">
        <h3 className="text-[14px] font-semibold">{title}</h3>
        <p className="text-[12.5px] text-muted">{description}</p>
      </figcaption>
      <EChart option={option} height={CHART_HEIGHT} label={label} group={GROUP} />
    </figure>
  );
}

export function TelemetryCharts({ history, plan }: { history: CompactFrame[]; plan?: MpcPlan }) {
  const range = useMemo(() => xRange(history, plan), [history, plan]);

  const junction = useMemo(() => {
    const frame = chartFrame("°C");
    const planPoints: Points = plan ? plan.horizon_s.map((h, i) => [plan.solved_at_s + h, plan.t_chip_c[i]]) : [];
    const baseline = lineSeries("Baseline", CHART_COLORS.baseline, extract(history, "baseline", "t_chip"));
    return {
      ...frame,
      xAxis: { ...frame.xAxis, ...range },
      series: [
        {
          ...baseline,
          markLine: {
            silent: true,
            symbol: "none",
            lineStyle: { color: CHART_COLORS.critical, type: "dashed", width: 1 },
            label: { formatter: "Throttle limit 85 °C", color: CHART_COLORS.text, position: "insideStartTop", fontSize: 11 },
            data: [{ yAxis: 85 }],
          },
        },
        lineSeries("MPC", CHART_COLORS.mpc, extract(history, "mpc", "t_chip")),
        { ...lineSeries("MPC plan", CHART_COLORS.mpc, planPoints, "dashed"), endLabel: { show: false } },
      ],
    };
  }, [history, plan, range]);

  const coolant = useMemo(() => {
    const frame = chartFrame("°C");
    const quiet = (series: ReturnType<typeof lineSeries>) => ({ ...series, endLabel: { show: false } });
    return {
      ...frame,
      xAxis: { ...frame.xAxis, ...range },
      series: [
        quiet(lineSeries("Baseline supply", CHART_COLORS.baseline, extract(history, "baseline", "t_supply"))),
        quiet(lineSeries("Baseline return", CHART_COLORS.baseline, extract(history, "baseline", "t_return"), "dotted")),
        quiet(lineSeries("MPC supply", CHART_COLORS.mpc, extract(history, "mpc", "t_supply"))),
        quiet(lineSeries("MPC return", CHART_COLORS.mpc, extract(history, "mpc", "t_return"), "dotted")),
      ],
    };
  }, [history, range]);

  const power = useMemo(() => {
    const frame = chartFrame("kW");
    return {
      ...frame,
      xAxis: { ...frame.xAxis, ...range },
      series: [
        lineSeries("Baseline", CHART_COLORS.baseline, extract(history, "baseline", "cooling_kw")),
        lineSeries("MPC", CHART_COLORS.mpc, extract(history, "mpc", "cooling_kw")),
      ],
    };
  }, [history, range]);

  const ppue = useMemo(() => {
    const frame = chartFrame("");
    return {
      ...frame,
      tooltip: { ...frame.tooltip, valueFormatter: (value: unknown) => (typeof value === "number" ? value.toFixed(4) : "–") },
      xAxis: { ...frame.xAxis, ...range },
      series: [
        lineSeries("Baseline", CHART_COLORS.baseline, extract(history, "baseline", "ppue")),
        lineSeries("MPC", CHART_COLORS.mpc, extract(history, "mpc", "ppue")),
      ],
    };
  }, [history, range]);

  return (
    <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
      <ChartCard
        title="Hottest GPU junction, °C"
        description="Dashed violet line: the MPC's current 4-minute forecast."
        option={junction}
        label="Line chart of the hottest junction temperature for baseline and MPC with the MPC forecast and the 85 degree throttle limit"
      />
      <ChartCard
        title="Coolant supply and return, °C"
        description="Solid lines supply, dotted lines return."
        option={coolant}
        label="Line chart of coolant supply and return temperatures for both controllers"
      />
      <ChartCard
        title="Cooling power, kW"
        description="Pumps, dry-cooler fans and trim chiller."
        option={power}
        label="Line chart of total cooling electrical power for both controllers"
      />
      <ChartCard
        title="Partial PUE"
        description="(IT + cooling power) / IT power."
        option={ppue}
        label="Line chart of partial power usage effectiveness for both controllers"
      />
    </div>
  );
}
