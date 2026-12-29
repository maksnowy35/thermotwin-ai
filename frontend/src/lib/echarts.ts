import { BarChart, LineChart, ScatterChart } from "echarts/charts";
import {
  AxisPointerComponent,
  GridComponent,
  LegendComponent,
  MarkLineComponent,
  MarkPointComponent,
  TooltipComponent,
} from "echarts/components";
import * as echarts from "echarts/core";
import { CanvasRenderer } from "echarts/renderers";

import { simClock } from "./format";

echarts.use([
  BarChart,
  LineChart,
  ScatterChart,
  GridComponent,
  TooltipComponent,
  LegendComponent,
  MarkLineComponent,
  MarkPointComponent,
  AxisPointerComponent,
  CanvasRenderer,
]);

export { echarts };

export const CHART_COLORS = {
  surface: "#222932",
  raised: "#2b333d",
  grid: "#2e3640",
  axis: "#3a4450",
  text: "#8d98a6",
  ink: "#dce2e9",
  baseline: "#12a08f",
  mpc: "#a985f5",
  warning: "#e9a93a",
  critical: "#ec5b5b",
};

const FONT = '"Archivo Variable", ui-sans-serif, system-ui, sans-serif';

export function chartFrame(unit: string) {
  return {
    animation: false,
    textStyle: { fontFamily: FONT, color: CHART_COLORS.text },
    grid: { left: 44, right: 86, top: 34, bottom: 26 },
    legend: {
      top: 4,
      left: 0,
      itemWidth: 14,
      itemHeight: 3,
      icon: "rect",
      textStyle: { color: CHART_COLORS.text, fontSize: 11.5 },
    },
    tooltip: {
      trigger: "axis" as const,
      backgroundColor: CHART_COLORS.raised,
      borderColor: CHART_COLORS.axis,
      textStyle: { color: CHART_COLORS.ink, fontSize: 12, fontFamily: FONT },
      axisPointer: { type: "line" as const, lineStyle: { color: CHART_COLORS.text, width: 1 } },
      valueFormatter: (value: unknown) => (typeof value === "number" ? `${value.toFixed(2)} ${unit}` : "–"),
    },
    xAxis: {
      type: "value" as const,
      axisLabel: { color: CHART_COLORS.text, fontSize: 11, formatter: (value: number) => simClock(value) },
      axisLine: { lineStyle: { color: CHART_COLORS.axis } },
      splitLine: { show: false },
      minInterval: 30,
    },
    yAxis: {
      type: "value" as const,
      scale: true,
      axisLabel: { color: CHART_COLORS.text, fontSize: 11 },
      splitLine: { lineStyle: { color: CHART_COLORS.grid } },
    },
  };
}

export type LineType = "solid" | "dashed" | "dotted";

export function lineSeries(name: string, color: string, data: [number, number][], lineType: LineType = "solid") {
  return {
    name,
    type: "line" as const,
    data,
    showSymbol: false,
    sampling: "lttb" as const,
    lineStyle: { width: 2, color, type: lineType },
    itemStyle: { color },
    emphasis: { disabled: true },
    endLabel: { show: true, formatter: "{a}", color: CHART_COLORS.text, fontSize: 11, distance: 6 },
  };
}
