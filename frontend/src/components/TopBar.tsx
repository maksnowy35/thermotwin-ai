import { OctagonAlert, TriangleAlert } from "lucide-react";

import type { ConnectionState } from "../hooks/useTwin";
import { fixed, simClock } from "../lib/format";
import type { Frame } from "../lib/types";

interface TopBarProps {
  frame: Frame | null;
  connection: ConnectionState;
}

function ConnectionText({ connection }: { connection: ConnectionState }) {
  if (connection === "live") return <span className="text-muted">Streaming</span>;
  if (connection === "connecting") return <span className="text-muted">Connecting</span>;
  if (connection === "reconnecting") {
    return <span className="inline-flex items-center gap-1 text-warning"><TriangleAlert size={14} /> Reconnecting</span>;
  }
  return <span className="inline-flex items-center gap-1 text-critical"><OctagonAlert size={14} /> Backend offline</span>;
}

export function TopBar({ frame, connection }: TopBarProps) {
  return (
    <header className="sticky top-0 z-20 border-b border-line bg-graphite/95 backdrop-blur">
      <div className="mx-auto flex max-w-[1880px] flex-wrap items-center gap-x-6 gap-y-2 px-4 py-2.5 lg:px-6">
        <div className="mr-2">
          <p className="text-[17px] font-semibold tracking-tight" style={{ fontStretch: "112%" }}>ThermoTwin</p>
          <p className="text-[12px] text-muted">150 kW direct-to-chip rack, CDU and heat recovery</p>
        </div>

        <div className="ml-auto flex items-center gap-5 text-[13px]">
          {frame && (
            <span className="readout hidden text-muted sm:inline">
              T+{simClock(frame.t_s)}, {fixed(frame.effective_speed ?? frame.speed, 0)}× real time
            </span>
          )}
          <ConnectionText connection={connection} />
        </div>
      </div>
    </header>
  );
}
