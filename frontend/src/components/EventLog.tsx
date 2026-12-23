import { Info, OctagonAlert, RefreshCw, TriangleAlert } from "lucide-react";
import { useCallback, useEffect, useState } from "react";

import { api } from "../lib/api";
import { controllerLabel, fixed, simClock } from "../lib/format";
import type { AnomalyEvent, RunRecord } from "../lib/types";

const SEVERITY = {
  critical: { icon: OctagonAlert, label: "Critical", className: "text-critical" },
  warning: { icon: TriangleAlert, label: "Warning", className: "text-warning" },
  info: { icon: Info, label: "Info", className: "text-muted" },
} as const;

function runSummary(run: RunRecord): string {
  const summary = run.summary as Record<string, unknown>;
  if (run.kind === "live" && typeof summary.cooling_energy_saving_pct === "number") {
    return `MPC used ${fixed(summary.cooling_energy_saving_pct, 0)} % less cooling energy`;
  }
  if (run.kind === "sweep" && summary.knee && typeof summary.knee === "object") {
    const knee = summary.knee as Record<string, number>;
    return `Knee at ${knee.flow_lpm} L/min, R ×${knee.r_scale}, ${knee.supply_c} °C`;
  }
  if (run.kind === "counterfactual") {
    const spec = (summary.spec ?? {}) as Record<string, number | boolean>;
    const parts = [`${spec.burst_level_kw} kW burst`];
    if (spec.pump_efficiency_drop_pct) parts.push(`pump −${spec.pump_efficiency_drop_pct} %`);
    if (spec.hx_fouling_pct) parts.push(`fouling +${spec.hx_fouling_pct} %`);
    if (spec.cold_plate_blockage_pct) parts.push(`cold plate ${spec.cold_plate_blockage_pct} % blocked`);
    if (spec.tim_degradation_pct) parts.push(`thermal paste +${spec.tim_degradation_pct} %`);
    if (spec.heatwave) parts.push("heatwave");
    return parts.join(", ");
  }
  return "";
}

export function EventLog({ events }: { events: AnomalyEvent[] }) {
  const [runs, setRuns] = useState<RunRecord[]>([]);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(() => {
    api.runs().then(setRuns).catch((failure: unknown) => setError(String(failure)));
  }, []);

  useEffect(refresh, [refresh]);

  const newestFirst = [...events].reverse();

  return (
    <div className="grid gap-4 xl:grid-cols-2">
      <section className="panel p-4" aria-label="Anomaly log">
        <h2 className="text-[15px] font-semibold">Anomaly log</h2>
        <p className="text-[12.5px] text-muted">
          Raised by residual-based fault detection on each controller's plant, stored in SQLite.
        </p>
        {newestFirst.length === 0 ? (
          <p className="mt-6 text-[13.5px] text-muted">
            No anomalies yet. Inject fouling or pump cavitation from the live twin and the detector will flag it within
            about 15 simulated seconds.
          </p>
        ) : (
          <ol className="mt-3 divide-y divide-line/70">
            {newestFirst.map((event, index) => {
              const severity = SEVERITY[event.severity];
              const Icon = severity.icon;
              return (
                <li key={`${event.seq ?? index}-${event.t_s}`} className="flex gap-3 py-2.5">
                  <Icon size={16} className={`mt-0.5 shrink-0 ${severity.className}`} aria-hidden />
                  <div className="min-w-0 text-[13px]">
                    <p className="text-ink">{event.message}</p>
                    <p className="readout text-[12px] text-muted">
                      {severity.label}, {controllerLabel(event.controller)}, t = {simClock(event.t_s)}
                    </p>
                  </div>
                </li>
              );
            })}
          </ol>
        )}
      </section>

      <section className="panel p-4" aria-label="Saved runs">
        <div className="flex items-start justify-between">
          <div>
            <h2 className="text-[15px] font-semibold">Saved runs</h2>
            <p className="text-[12.5px] text-muted">Live sessions, copilot counterfactuals and sweeps.</p>
          </div>
          <button type="button" onClick={refresh} className="rounded-md p-1 text-muted hover:text-ink" aria-label="Refresh saved runs">
            <RefreshCw size={16} />
          </button>
        </div>
        {error && <p className="mt-3 text-[13px] text-critical">Could not load runs: {error}</p>}
        {runs.length === 0 ? (
          <p className="mt-6 text-[13.5px] text-muted">
            Nothing saved yet. Run a sweep, ask the copilot for a counterfactual, or restart a twin after a few minutes.
          </p>
        ) : (
          <div className="mt-3 overflow-x-auto">
            <table className="w-full text-[12.5px]">
              <thead className="text-left text-muted">
                <tr><th className="py-1 font-normal">Kind</th><th className="font-normal">Saved</th>
                  <th className="font-normal">Simulated</th><th className="font-normal">Result</th></tr>
              </thead>
              <tbody>
                {runs.map((run) => (
                  <tr key={run.id} className="border-t border-line/70 align-top">
                    <td className="py-1.5 pr-3">{run.kind}</td>
                    <td className="readout pr-3 text-muted">{new Date(run.created_at).toLocaleTimeString()}</td>
                    <td className="readout pr-3">{simClock(run.sim_duration_s)}</td>
                    <td>{runSummary(run)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
