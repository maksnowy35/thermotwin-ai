import type {
  AnnualRequest,
  AnnualResult,
  ChatMessage,
  CopilotInfo,
  CopilotReply,
  OpenSessionResponse,
  RunRecord,
  AnomalyEvent,
  ScenarioAction,
  ScenarioStatus,
  SettingsPatch,
  SweepRequest,
  SweepResult,
} from "./types";

const API_BASE: string = import.meta.env.VITE_API_BASE ?? "";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(`Request to ${path} failed with ${response.status}: ${detail.slice(0, 200)}`);
  }
  return (await response.json()) as T;
}

const json = (body: unknown): RequestInit => ({ body: JSON.stringify(body) });

export const api = {
  openSession: (sessionId: string) => request<OpenSessionResponse>(`/api/twin/${sessionId}`, { method: "POST" }),

  resetSession: (sessionId: string) => request<OpenSessionResponse>(`/api/twin/${sessionId}/reset`, { method: "POST" }),

  applyAction: (sessionId: string, action: ScenarioAction, value?: number) =>
    request<ScenarioStatus>(`/api/twin/${sessionId}/action`, { method: "POST", ...json({ action, value }) }),

  updateSettings: (sessionId: string, patch: SettingsPatch) =>
    request<{ speed: number; scenario: ScenarioStatus }>(`/api/twin/${sessionId}/settings`, {
      method: "PATCH",
      ...json(patch),
    }),

  sweep: (body: SweepRequest) => request<SweepResult>("/api/sweep", { method: "POST", ...json(body) }),

  annual: (body: AnnualRequest) => request<AnnualResult>("/api/annual", { method: "POST", ...json(body) }),

  copilotInfo: () => request<CopilotInfo>("/api/copilot/info"),

  chat: (sessionId: string, message: string, history: ChatMessage[]) =>
    request<CopilotReply>("/api/copilot/chat", {
      method: "POST",
      ...json({
        session_id: sessionId,
        message,
        history: history.slice(-12).map(({ role, content }) => ({ role, content: content.slice(0, 8000) })),
      }),
    }),

  runs: () => request<RunRecord[]>("/api/runs?limit=40"),

  anomalies: (sessionId: string) =>
    request<(AnomalyEvent & { id: number; created_at: string })[]>(`/api/anomalies?session_id=${sessionId}`),
};

export const streamUrl = (sessionId: string): string => `${API_BASE}/api/twin/${sessionId}/stream`;
