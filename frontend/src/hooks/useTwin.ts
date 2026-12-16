import { useCallback, useEffect, useMemo, useState } from "react";

import { api, streamUrl } from "../lib/api";
import {
  CONTROLLERS,
  HISTORY_KEYS,
  type AnomalyEvent,
  type CompactFrame,
  type Frame,
  type ScenarioAction,
  type SettingsPatch,
  type Telemetry,
} from "../lib/types";

const SESSION_KEY = "thermotwin-session";
const MAX_HISTORY = 720;

export type ConnectionState = "connecting" | "live" | "reconnecting" | "offline";

function loadSessionId(): string {
  const stored = window.localStorage.getItem(SESSION_KEY);
  if (stored && /^[A-Za-z0-9_-]{8,64}$/.test(stored)) return stored;
  const created = `tt-${crypto.randomUUID()}`;
  window.localStorage.setItem(SESSION_KEY, created);
  return created;
}

function compact(frame: Frame): CompactFrame {
  const pick = (telemetry: Telemetry) =>
    Object.fromEntries(HISTORY_KEYS.map((key) => [key, telemetry[key]])) as CompactFrame["plants"]["mpc"];
  return {
    t_s: frame.t_s,
    env: frame.env,
    plants: { baseline: pick(frame.plants.baseline), mpc: pick(frame.plants.mpc) },
  };
}

export function useTwin() {
  const sessionId = useMemo(loadSessionId, []);
  const [frame, setFrame] = useState<Frame | null>(null);
  const [history, setHistory] = useState<CompactFrame[]>([]);
  const [events, setEvents] = useState<AnomalyEvent[]>([]);
  const [connection, setConnection] = useState<ConnectionState>("connecting");
  const [error, setError] = useState<string | null>(null);
  const [generation, setGeneration] = useState(0);

  useEffect(() => {
    let source: EventSource | null = null;
    let cancelled = false;
    setConnection("connecting");

    api
      .openSession(sessionId)
      .then((opened) => {
        if (cancelled) return;
        setFrame(opened.snapshot);
        setHistory(opened.history);
        setEvents(opened.anomalies);
        setError(null);

        source = new EventSource(streamUrl(sessionId));
        source.addEventListener("frame", (message) => {
          const next = JSON.parse((message as MessageEvent<string>).data) as Frame;
          setFrame(next);
          setHistory((previous) => [...previous.slice(-(MAX_HISTORY - 1)), compact(next)]);
          if (next.events.length > 0) setEvents((previous) => [...previous, ...next.events].slice(-300));
          setConnection("live");
        });
        // EventSource reconnects on its own; we only surface the state
        source.onerror = () => setConnection("reconnecting");
      })
      .catch((failure: unknown) => {
        if (cancelled) return;
        setConnection("offline");
        setError(failure instanceof Error ? failure.message : String(failure));
      });

    return () => {
      cancelled = true;
      source?.close();
    };
  }, [sessionId, generation]);

  const applyAction = useCallback(
    async (action: ScenarioAction, value?: number) => {
      try {
        await api.applyAction(sessionId, action, value);
      } catch (failure) {
        setError(failure instanceof Error ? failure.message : String(failure));
      }
    },
    [sessionId],
  );

  const updateSettings = useCallback(
    async (patch: SettingsPatch) => {
      try {
        await api.updateSettings(sessionId, patch);
      } catch (failure) {
        setError(failure instanceof Error ? failure.message : String(failure));
      }
    },
    [sessionId],
  );

  const resetTwin = useCallback(async () => {
    await api.resetSession(sessionId);
    setHistory([]);
    setEvents([]);
    setGeneration((value) => value + 1);
  }, [sessionId]);

  const reconnect = useCallback(() => setGeneration((value) => value + 1), []);

  return { sessionId, frame, history, events, connection, error, applyAction, updateSettings, resetTwin, reconnect };
}

export type TwinApi = ReturnType<typeof useTwin>;

export { CONTROLLERS };
