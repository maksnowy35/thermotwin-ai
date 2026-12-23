import { Cpu, DropletOff, Eraser, Filter, Gauge, RotateCcw, Sun, Zap } from "lucide-react";
import { useEffect, useRef, useState, type ReactNode } from "react";

import type { TwinApi } from "../hooks/useTwin";
import { fixed, simClock } from "../lib/format";
import type { Frame, ManifoldLayout, ScenarioAction, SettingsPatch } from "../lib/types";

interface EventButtonProps {
  icon: ReactNode;
  title: string;
  detail: string;
  active: boolean;
  onToggle: () => void;
}

function EventButton({ icon, title, detail, active, onToggle }: EventButtonProps) {
  return (
    <button
      type="button"
      onClick={onToggle}
      aria-pressed={active}
      className={`flex w-full items-start gap-3 rounded-lg border px-3 py-2.5 text-left transition-colors ${
        active ? "border-ink/70 bg-raised" : "border-line bg-panel hover:border-muted"
      }`}
    >
      <span className={`mt-0.5 ${active ? "text-ink" : "text-muted"}`}>{icon}</span>
      <span className="min-w-0">
        <span className="block font-medium text-ink">{title}</span>
        <span className="readout block text-[12.5px] text-muted">{detail}</span>
      </span>
    </button>
  );
}

interface SliderProps {
  label: string;
  unit: string;
  min: number;
  max: number;
  step: number;
  value: number;
  onCommit: (value: number) => void;
}

function Slider({ label, unit, min, max, step, value, onCommit }: SliderProps) {
  const [draft, setDraft] = useState(value);
  const timer = useRef<number | undefined>(undefined);

  useEffect(() => setDraft(value), [value]);

  const change = (next: number) => {
    setDraft(next);
    window.clearTimeout(timer.current);
    // debounce so a drag sends one request, not forty
    timer.current = window.setTimeout(() => onCommit(next), 250);
  };

  return (
    <label className="block">
      <span className="flex items-baseline justify-between text-[13px]">
        <span className="text-muted">{label}</span>
        <span className="readout text-ink">
          {fixed(draft, step < 1 ? 1 : 0)} {unit}
        </span>
      </span>
      <input
        type="range"
        className="slider mt-1"
        min={min}
        max={max}
        step={step}
        value={draft}
        onChange={(event) => change(Number(event.target.value))}
      />
    </label>
  );
}

const LAYOUTS: { id: ManifoldLayout; label: string; detail: string }[] = [
  { id: "U", label: "U-type", detail: "Return leaves at the bottom" },
  { id: "Z", label: "Z-type", detail: "Return leaves at the top" },
];

function ManifoldChoice({ value, onChange }: { value: ManifoldLayout; onChange: (layout: ManifoldLayout) => void }) {
  return (
    <fieldset>
      <legend className="text-[13px] text-muted">Rack manifold</legend>
      <div className="mt-1 grid grid-cols-2 gap-1 rounded-lg border border-line p-1">
        {LAYOUTS.map((layout) => (
          <label
            key={layout.id}
            className={`cursor-pointer rounded-md px-2 py-1.5 text-[13px] transition-colors has-[:focus-visible]:outline has-[:focus-visible]:outline-2 ${
              value === layout.id ? "bg-raised text-ink" : "text-muted hover:text-ink"
            }`}
          >
            <input type="radio" name="manifold" value={layout.id} checked={value === layout.id}
                   onChange={() => onChange(layout.id)} className="sr-only" />
            <span className="block font-medium">{layout.label}</span>
            <span className="block text-[11.5px] text-muted">{layout.detail}</span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}

interface ScenarioPanelProps {
  frame: Frame;
  twin: TwinApi;
}

export function ScenarioPanel({ frame, twin }: ScenarioPanelProps) {
  const { scenario, env } = frame;
  const burst = scenario.burst;
  const fouled = scenario.hx_fouling > 0;
  const pumpWorn = scenario.pump_health < 1;
  const blocked = scenario.blocked_cold_plate;
  const aged = scenario.tim_degradation > 0;

  const act = (action: ScenarioAction, value?: number) => void twin.applyAction(action, value);
  const settle = (patch: SettingsPatch) => void twin.updateSettings(patch);

  const burstDetail = !burst
    ? "85 → 150 kW step, announced 60 s ahead"
    : burst.phase === "scheduled"
      ? `Scheduler starts it in ${fixed(burst.starts_in_s, 0)} s`
      : `Running at ${fixed(burst.level_kw, 0)} kW, ${simClock(burst.remaining_s)} left`;

  return (
    <aside className="flex flex-col gap-5" aria-label="Scenario and fault injection">
      <section className="flex flex-col gap-2">
        <h2 className="text-[15px] font-semibold">Inject events</h2>
        <p className="text-[12.5px] text-muted">Both controllers see the same events at the same time.</p>
        <EventButton
          icon={<Zap size={18} />}
          title="LLM training burst"
          detail={burstDetail}
          active={burst !== null}
          onToggle={() => act(burst ? "end_burst" : "burst")}
        />
        <EventButton
          icon={<Sun size={18} />}
          title="Heatwave"
          detail={scenario.heatwave ? `Outdoor air at ${fixed(env.t_db_c)} °C` : "22 → 38 °C over two minutes"}
          active={scenario.heatwave}
          onToggle={() => act(scenario.heatwave ? "end_heatwave" : "heatwave")}
        />
        <EventButton
          icon={<Filter size={18} />}
          title="Heat exchanger fouling"
          detail={fouled ? `+${fixed(scenario.hx_fouling * 100, 0)} % thermal resistance` : "+40 % thermal resistance"}
          active={fouled}
          onToggle={() => act("fouling", fouled ? 0 : 0.4)}
        />
        <EventButton
          icon={<Gauge size={18} />}
          title="Pump cavitation"
          detail={pumpWorn ? `Impeller at ${fixed(scenario.pump_health * 100, 0)} % of its curve` : "−25 % flow and efficiency"}
          active={pumpWorn}
          onToggle={() => act("pump_degradation", pumpWorn ? 1 : 0.75)}
        />
        <EventButton
          icon={<DropletOff size={18} />}
          title="Blocked cold plate"
          detail={blocked
            ? `Tray ${blocked.tray}: ${fixed(blocked.blocked_pct, 0)} % of micro-channels blocked`
            : "Half the micro-channels on tray 12"}
          active={blocked !== null}
          onToggle={() => act("cold_plate_blockage", blocked ? 0 : 0.5)}
        />
        <EventButton
          icon={<Cpu size={18} />}
          title="Aged thermal paste"
          detail={aged
            ? `+${fixed(scenario.tim_degradation * 100, 0)} % die-to-plate resistance on every GPU`
            : "+40 % die-to-plate resistance, unknown to the model"}
          active={aged}
          onToggle={() => act("tim_aging", aged ? 0 : 0.4)}
        />
        <button
          type="button"
          onClick={() => act("clear_all")}
          className="mt-1 inline-flex items-center gap-2 self-start rounded-md px-2 py-1 text-[13px] text-muted hover:text-ink"
        >
          <Eraser size={15} /> Clear all events
        </button>
      </section>

      <section className="flex flex-col gap-3">
        <h2 className="text-[15px] font-semibold">Operating conditions</h2>
        <Slider label="Base IT load" unit="kW" min={40} max={150} step={5} value={scenario.base_load_kw}
                onCommit={(value) => settle({ base_load_kw: value })} />
        <Slider label="Outdoor temperature" unit="°C" min={-10} max={40} step={1} value={scenario.nominal_ambient_c}
                onCommit={(value) => settle({ ambient_c: value })} />
        <Slider label="Relative humidity" unit="%" min={10} max={90} step={5} value={scenario.nominal_rh_pct}
                onCommit={(value) => settle({ rh_pct: value })} />
        <ManifoldChoice value={scenario.manifold} onChange={(layout) => settle({ manifold: layout })} />
        <Slider label="Simulation speed" unit="×" min={1} max={60} step={1} value={frame.speed}
                onCommit={(value) => settle({ speed: value })} />
        {frame.effective_speed !== undefined && frame.effective_speed > 0 && frame.effective_speed < frame.speed - 0.5 && (
          <p className="text-[12.5px] text-muted">
            Running at {fixed(frame.effective_speed, 1)}× because the server is CPU-limited.
          </p>
        )}
      </section>

      <button
        type="button"
        onClick={() => void twin.resetTwin()}
        className="inline-flex items-center gap-2 self-start rounded-md border border-line px-3 py-1.5 text-[13px] text-muted hover:border-muted hover:text-ink"
      >
        <RotateCcw size={15} /> Restart the twin
      </button>
    </aside>
  );
}
