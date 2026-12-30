import { LoaderCircle, Send, X } from "lucide-react";
import { useEffect, useMemo, useRef, useState, type FormEvent, type KeyboardEvent } from "react";

import { api } from "../lib/api";
import { CHART_COLORS, chartFrame, lineSeries } from "../lib/echarts";
import { fixed } from "../lib/format";
import type { ChatMessage, CopilotInfo, CounterfactualResult, ToolCall } from "../lib/types";
import { EChart } from "./EChart";
import { Markdown } from "./Markdown";

const SUGGESTIONS = [
  "Run a counterfactual: what happens if pump efficiency drops by 30% during a 150 kW burst?",
  "What if half of one tray's cold-plate channels clog during a 150 kW burst?",
  "Diagnose the current anomalies",
  "What is the status right now?",
  "Which flow and cold-plate design sits at the knee of the Pareto front?",
  "What would a booster heat pump save over a typical year?",
];

const TOOL_NAMES: Record<string, string> = {
  run_counterfactual: "Ran counterfactual simulation",
  diagnose_faults: "Ran fault diagnosis",
  get_live_telemetry: "Read live telemetry",
  run_pareto_sweep: "Ran Pareto sweep",
  run_annual_report: "Ran annual evaluation",
};

function providerText(info: CopilotInfo | null): string {
  if (!info) return "Connecting…";
  if (info.provider === "local-deterministic") return "Offline engine, no LLM configured";
  return `${info.provider === "anthropic" ? "Anthropic" : "OpenAI-compatible"} model ${info.model}`;
}

function CounterfactualChart({ result }: { result: CounterfactualResult }) {
  const option = useMemo(() => {
    const frame = chartFrame("°C");
    const toPoints = (run: CounterfactualResult["results"]["mpc"]["faulted"]): [number, number][] =>
      run.series.t_s.map((t, i) => [t, run.series.t_chip[i]]);
    return {
      ...frame,
      grid: { left: 36, right: 70, top: 28, bottom: 22 },
      series: [
        lineSeries("Baseline", CHART_COLORS.baseline, toPoints(result.results.baseline.faulted)),
        lineSeries("MPC", CHART_COLORS.mpc, toPoints(result.results.mpc.faulted)),
      ],
    };
  }, [result]);
  return (
    <figure className="m-0 mt-2 rounded-lg border border-line p-2">
      <figcaption className="px-1 text-[12px] text-muted">Junction temperature in the faulted run</figcaption>
      <EChart option={option} height={150} label="Junction temperature of both controllers in the counterfactual run" />
    </figure>
  );
}

function ToolCallCard({ call }: { call: ToolCall }) {
  const counterfactual = call.name === "run_counterfactual" && call.result ? (call.result as CounterfactualResult) : null;
  return (
    <div className="rounded-lg border border-line bg-graphite/60 px-3 py-2 text-[12.5px]">
      <div className="flex items-baseline justify-between gap-3">
        <span className="font-medium text-ink">{TOOL_NAMES[call.name] ?? call.name}</span>
        <span className="readout text-faint">{fixed(call.duration_ms / 1000, 1)} s</span>
      </div>
      <p className="readout mt-0.5 text-muted">{call.summary}</p>
      {Object.keys(call.arguments).length > 0 && (
        <p className="readout mt-1 break-words text-faint">{JSON.stringify(call.arguments)}</p>
      )}
      {counterfactual && <CounterfactualChart result={counterfactual} />}
    </div>
  );
}

interface CopilotDrawerProps {
  open: boolean;
  sessionId: string;
  onClose: () => void;
}

export function CopilotDrawer({ open, sessionId, onClose }: CopilotDrawerProps) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [info, setInfo] = useState<CopilotInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    if (!open) return;
    inputRef.current?.focus();
    if (!info) api.copilotInfo().then(setInfo).catch(() => setInfo(null));
  }, [open, info]);

  useEffect(() => {
    listRef.current?.scrollTo({ top: listRef.current.scrollHeight });
  }, [messages, busy]);

  useEffect(() => {
    if (!open) return;
    const closeOnEscape = (event: globalThis.KeyboardEvent) => event.key === "Escape" && onClose();
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [open, onClose]);

  const ask = async (question: string) => {
    const text = question.trim();
    if (!text || busy) return;
    const history = messages;
    setMessages([...history, { role: "user", content: text }]);
    setDraft("");
    setBusy(true);
    setError(null);
    try {
      const reply = await api.chat(sessionId, text, history);
      setMessages((current) => [
        ...current,
        {
          role: "assistant",
          content: reply.answer,
          toolCalls: reply.tool_calls,
          provider: reply.provider,
          model: reply.model,
          latencyMs: reply.latency_ms,
          fallbackReason: reply.fallback_reason,
        },
      ]);
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : String(failure));
    } finally {
      setBusy(false);
    }
  };

  const submit = (event: FormEvent) => {
    event.preventDefault();
    void ask(draft);
  };

  const sendOnEnter = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void ask(draft);
    }
  };

  return (
    <aside
      role="dialog"
      aria-modal="false"
      aria-labelledby="copilot-title"
      hidden={!open}
      className="fixed inset-y-0 right-0 z-30 flex w-full flex-col border-l border-line bg-panel shadow-[-12px_0_32px_rgba(0,0,0,0.35)] sm:w-[460px]"
    >
      <header className="flex items-start justify-between gap-3 border-b border-line px-4 py-3">
        <div>
          <h2 id="copilot-title" className="text-[15px] font-semibold">Engineering copilot</h2>
          <p className="text-[12.5px] text-muted">{providerText(info)}</p>
        </div>
        <button type="button" onClick={onClose} className="rounded-md p-1 text-muted hover:text-ink" aria-label="Close copilot">
          <X size={18} />
        </button>
      </header>

      <div ref={listRef} className="flex-1 space-y-4 overflow-y-auto px-4 py-4" aria-live="polite">
        {messages.length === 0 && (
          <div className="space-y-3">
            <p className="text-[13.5px] text-muted">
              Ask about the live twin. Every number in the answer comes from a simulation the copilot runs or from
              live telemetry.
            </p>
            <div className="flex flex-col gap-2">
              {SUGGESTIONS.map((suggestion) => (
                <button
                  key={suggestion}
                  type="button"
                  onClick={() => void ask(suggestion)}
                  className="rounded-lg border border-line px-3 py-2 text-left text-[13px] text-ink/90 hover:border-muted"
                >
                  {suggestion}
                </button>
              ))}
            </div>
          </div>
        )}

        {messages.map((message, index) =>
          message.role === "user" ? (
            <div key={index} className="ml-8 rounded-lg bg-raised px-3 py-2 text-[13.5px]">{message.content}</div>
          ) : (
            <div key={index} className="space-y-2">
              {message.toolCalls?.map((call, i) => <ToolCallCard key={i} call={call} />)}
              <Markdown text={message.content} />
              <p className="text-[11.5px] text-faint">
                {message.provider === "local-deterministic" ? "Offline engine" : message.model}
                {message.latencyMs !== undefined && `, ${fixed(message.latencyMs / 1000, 1)} s`}
                {message.fallbackReason && message.provider === "local-deterministic" && info?.provider !== "local-deterministic"
                  ? `, LLM unavailable: ${message.fallbackReason}`
                  : ""}
              </p>
            </div>
          ),
        )}

        {busy && (
          <p className="inline-flex items-center gap-2 text-[13px] text-muted">
            <LoaderCircle size={15} className="animate-spin motion-reduce:animate-none" /> Running the twin…
          </p>
        )}
        {error && <p className="text-[13px] text-critical">The copilot request failed: {error}</p>}
      </div>

      <form onSubmit={submit} className="flex items-end gap-2 border-t border-line px-4 py-3">
        <label htmlFor="copilot-input" className="sr-only">Question for the copilot</label>
        <textarea
          id="copilot-input"
          ref={inputRef}
          rows={2}
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
          onKeyDown={sendOnEnter}
          maxLength={2000}
          placeholder="What happens if the HX fouls by 60 % during a heatwave?"
          className="min-h-[44px] flex-1 resize-none rounded-lg border border-line bg-graphite px-3 py-2 text-[13.5px] text-ink placeholder:text-faint focus:border-muted focus:outline-none"
        />
        <button
          type="submit"
          disabled={busy || !draft.trim()}
          className="inline-flex h-[44px] items-center gap-1.5 rounded-lg bg-ink px-3 text-[13.5px] font-medium text-graphite disabled:opacity-40"
        >
          <Send size={15} /> Ask
        </button>
      </form>
    </aside>
  );
}
