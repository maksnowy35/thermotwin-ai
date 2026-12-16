import type { EChartsCoreOption } from "echarts/core";
import { useEffect, useRef } from "react";

import { echarts } from "../lib/echarts";

interface EChartProps {
  option: EChartsCoreOption;
  height: number;
  label: string;
  group?: string;
}

export function EChart({ option, height, label, group }: EChartProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    const chart = echarts.init(container, undefined, { renderer: "canvas" });
    chartRef.current = chart;
    if (group) {
      chart.group = group;
      echarts.connect(group);
    }
    const observer = new ResizeObserver(() => chart.resize());
    observer.observe(container);
    return () => {
      observer.disconnect();
      chart.dispose();
      chartRef.current = null;
    };
  }, [group]);

  useEffect(() => {
    chartRef.current?.setOption(option, { lazyUpdate: true });
  }, [option]);

  return <div ref={containerRef} role="img" aria-label={label} style={{ height, width: "100%" }} />;
}
