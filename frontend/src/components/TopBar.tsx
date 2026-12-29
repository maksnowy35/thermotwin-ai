import { MessageSquare, OctagonAlert, TriangleAlert } from "lucide-react";

import type { ConnectionState } from "../hooks/useTwin";
import { fixed, simClock } from "../lib/format";
import type { Frame } from "../lib/types";

export type Tab = "live" | "pareto" | "annual" | "events";

const TABS: { id: Tab; label: string }[] = [
  { id: "live", label: "Live twin" },
  { id: "pareto", label: "Pareto explorer" },
  { id: "annual", label: "Annual energy" },
  { id: "events", label: "Event log" },
];

interface TopBarProps {
  tab: Tab;
  onTab: (tab: Tab) => void;
  frame: Frame | null;
  connection: ConnectionState;
  eventCount: number;
  onOpenCopilot: () => void;
}

function ConnectionText({ connection }: { connection: ConnectionState }) {
  if (connection === "live") return <span className="text-muted">Streaming</span>;
  if (connection === "connecting") return <span className="text-muted">Connecting</span>;
  if (connection === "reconnecting") {
    return <span className="inline-flex items-center gap-1 text-warning"><TriangleAlert size={14} /> Reconnecting</span>;
  }
  return <span className="inline-flex items-center gap-1 text-critical"><OctagonAlert size={14} /> Backend offline</span>;
}

export function TopBar({ tab, onTab, frame, connection, eventCount, onOpenCopilot }: TopBarProps) {
  return (
    <header className="sticky top-0 z-20 border-b border-line bg-graphite/95 backdrop-blur">
      <div className="mx-auto flex max-w-[1880px] flex-wrap items-center gap-x-6 gap-y-2 px-4 py-2.5 lg:px-6">
        <div className="mr-2">
          <p className="text-[17px] font-semibold tracking-tight" style={{ fontStretch: "112%" }}>ThermoTwin</p>
          <p className="text-[12px] text-muted">150 kW direct-to-chip rack, CDU and heat recovery</p>
        </div>

        <nav role="tablist" aria-label="Views" className="-mx-1 flex max-w-full gap-1 overflow-x-auto px-1">
          {TABS.map((item) => (
            <button
              key={item.id}
              role="tab"
              type="button"
              aria-selected={tab === item.id}
              onClick={() => onTab(item.id)}
              className={`whitespace-nowrap rounded-md px-2.5 py-1.5 text-[13.5px] sm:px-3 ${
                tab === item.id ? "bg-raised text-ink" : "text-muted hover:text-ink"
              }`}
            >
              {item.label}
              {item.id === "events" && eventCount > 0 && <span className="readout ml-1.5 text-faint">{eventCount}</span>}
            </button>
          ))}
        </nav>

        <div className="ml-auto flex items-center gap-5 text-[13px]">
          {frame && (
            <span className="readout hidden text-muted sm:inline">
              T+{simClock(frame.t_s)}, {fixed(frame.effective_speed ?? frame.speed, 0)}× real time
            </span>
          )}
          <ConnectionText connection={connection} />
          <button
            type="button"
            onClick={onOpenCopilot}
            className="inline-flex items-center gap-2 rounded-lg border border-line px-3 py-1.5 text-ink hover:border-muted"
          >
            <MessageSquare size={15} /> Ask the copilot
          </button>
        </div>
      </div>
    </header>
  );
}
