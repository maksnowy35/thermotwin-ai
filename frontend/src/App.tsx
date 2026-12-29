import { useCallback, useState } from "react";

import { AnnualReport } from "./components/AnnualReport";
import { CopilotDrawer } from "./components/CopilotDrawer";
import { EventLog } from "./components/EventLog";
import { KpiBoard } from "./components/KpiBoard";
import { LearningCard } from "./components/LearningCard";
import { ParetoExplorer } from "./components/ParetoExplorer";
import { PidDiagram } from "./components/PidDiagram";
import { ScenarioPanel } from "./components/ScenarioPanel";
import { TelemetryCharts } from "./components/TelemetryCharts";
import { TopBar, type Tab } from "./components/TopBar";
import { useTwin } from "./hooks/useTwin";
import { controllerLabel, fixed } from "./lib/format";
import { LEGEND_STOPS, SCALE_MAX_C, SCALE_MIN_C } from "./lib/thermal";
import { CONTROLLERS, type ControllerId, type Frame } from "./lib/types";

const CONTROLLER_COLOR: Record<ControllerId, string> = { baseline: "#12a08f", mpc: "#a985f5" };

function CoolantLegend() {
  const gradient = `linear-gradient(90deg, ${LEGEND_STOPS.map((s) => s.color).join(", ")})`;
  return (
    <div className="flex items-center gap-2 whitespace-nowrap text-[12px] text-muted" aria-label="Coolant temperature colour scale">
      <span className="readout">{SCALE_MIN_C} °C</span>
      <span className="h-2 w-28 rounded-full" style={{ background: gradient }} aria-hidden />
      <span className="readout">{SCALE_MAX_C} °C</span>
    </div>
  );
}

function ProcessView({ frame }: { frame: Frame }) {
  const [view, setView] = useState<ControllerId>("mpc");
  const telemetry = frame.plants[view];
  const plan = frame.plants.mpc.plan;

  return (
    <section className="panel p-3 lg:p-4" aria-label="Process view">
      <div className="flex flex-wrap items-center justify-between gap-3 px-1">
        <div>
          <h2 className="text-[15px] font-semibold">Process view</h2>
          <p className="text-[12.5px] text-muted">
            Pipes are coloured by coolant temperature; dash speed follows flow.
            {view === "mpc" && plan && (
              <>
                {" "}MPC target: {fixed(plan.target_supply_c)} °C supply, {fixed(plan.target_flow_lpm, 0)} L/min, solved
                in {fixed(plan.solve_ms, 0)} ms
                {plan.hotspot_ratio > 1.05 && <>, planning for a hot tray ({fixed(plan.hotspot_ratio, 2)}× the mean rise)</>}
                {plan.contingency_ready ? "." : "; no reserve left for an unplanned burst."}
              </>
            )}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-4">
          <CoolantLegend />
          <div role="radiogroup" aria-label="Controller shown in the diagram" className="flex rounded-lg border border-line p-0.5">
            {CONTROLLERS.map((id) => (
              <button
                key={id}
                type="button"
                role="radio"
                aria-checked={view === id}
                onClick={() => setView(id)}
                className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-md px-2.5 py-1 text-[13px] ${
                  view === id ? "bg-raised text-ink" : "text-muted hover:text-ink"
                }`}
              >
                <span className="inline-block h-[3px] w-3 rounded-full" style={{ background: CONTROLLER_COLOR[id] }} aria-hidden />
                {controllerLabel(id)}
              </button>
            ))}
          </div>
        </div>
      </div>
      <div className="mt-2 overflow-x-auto">
        <PidDiagram telemetry={telemetry} env={frame.env} controller={view} />
      </div>
    </section>
  );
}

function StatusScreen({ title, detail, onRetry }: { title: string; detail: string; onRetry?: () => void }) {
  return (
    <div className="mx-auto mt-24 max-w-md px-6 text-center">
      <h1 className="text-[20px] font-semibold">{title}</h1>
      <p className="mt-2 text-[14px] text-muted">{detail}</p>
      {onRetry && (
        <button type="button" onClick={onRetry} className="mt-5 rounded-lg border border-line px-4 py-2 hover:border-muted">
          Try again
        </button>
      )}
    </div>
  );
}

export default function App() {
  const twin = useTwin();
  const [tab, setTab] = useState<Tab>("live");
  const [copilotOpen, setCopilotOpen] = useState(false);
  const closeCopilot = useCallback(() => setCopilotOpen(false), []);
  const { frame } = twin;

  let content;
  if (!frame && twin.connection === "offline") {
    content = (
      <StatusScreen
        title="The simulation backend is not reachable"
        detail={`${twin.error ?? "No response."} Start it with "uvicorn app.main:app" in backend/, or "docker compose up".`}
        onRetry={twin.reconnect}
      />
    );
  } else if (!frame) {
    content = (
      <StatusScreen
        title="Settling the twin"
        detail="The first visit after a server start computes the steady state of both plants, which takes a few seconds."
      />
    );
  } else if (tab === "pareto") {
    content = <ParetoExplorer />;
  } else if (tab === "annual") {
    content = <AnnualReport />;
  } else if (tab === "events") {
    content = <EventLog events={twin.events} />;
  } else {
    content = (
      <div className="grid gap-4 lg:grid-cols-[268px_minmax(0,1fr)] 2xl:grid-cols-[268px_minmax(0,1fr)_380px]">
        <div className="order-2 lg:order-1">
          <ScenarioPanel frame={frame} twin={twin} />
        </div>
        <div className="order-1 flex min-w-0 flex-col gap-4 lg:order-2">
          <ProcessView frame={frame} />
          <div className="flex flex-col gap-4 2xl:hidden">
            <KpiBoard frame={frame} />
            <LearningCard frame={frame} twin={twin} />
          </div>
          <TelemetryCharts history={twin.history} plan={frame.plants.mpc.plan} />
        </div>
        <div className="order-3 hidden flex-col gap-4 2xl:flex">
          <KpiBoard frame={frame} />
          <LearningCard frame={frame} twin={twin} />
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen">
      <TopBar
        tab={tab}
        onTab={setTab}
        frame={frame}
        connection={twin.connection}
        eventCount={twin.events.filter((event) => event.state === "raised").length}
        onOpenCopilot={() => setCopilotOpen(true)}
      />
      <main className="mx-auto max-w-[1880px] px-4 py-4 lg:px-6">{content}</main>
      <CopilotDrawer open={copilotOpen} sessionId={twin.sessionId} onClose={closeCopilot} />
    </div>
  );
}
