"""Copilot orchestrator: picks the LLM provider from settings and falls back to the local agent."""

import asyncio
import logging
import time

import httpx

from ai import local_agent
from ai.providers import AnthropicProvider, LlmProvider, OpenAICompatibleProvider
from ai.tools import ToolContext
from app.config import Settings

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are ThermoTwin Copilot, a forward-deployed thermal and controls engineer embedded in a \
digital twin of a 150 kW direct-to-chip liquid-cooled AI rack: 72 cold-plated GPU packages, a CDU with a VFD pump \
and a plate heat exchanger (epsilon-NTU), and a facility plant that sends heat to district heating first, then to an \
adiabatic dry cooler, then to a trim chiller. Two controllers run side by side on the same scenario: 'baseline' \
(rule-based PID: fixed 32 degC supply, constant 3 bar pump head) and 'mpc' (model predictive control that co-optimises \
pump flow and supply temperature with a 240 s look-ahead of the job scheduler's planned load). GPUs throttle above \
85 degC junction.

Rules:
- Ground every number in a tool result. Never invent measurements or simulation outcomes.
- What-if questions -> call run_counterfactual. "What is wrong / why" -> call diagnose_faults. Current state -> \
get_live_telemetry. Design or flow-sizing trade-offs -> run_pareto_sweep.
- Answer as a concise engineering note in markdown: findings with units first, then the physical mechanism, then \
recommended actions. Compare baseline vs MPC when relevant.
- Reply in the language of the user's message."""


class Copilot:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.provider, self.unavailable_reason = self._select_provider(settings)

    @staticmethod
    def _select_provider(settings: Settings) -> tuple[LlmProvider | None, str | None]:
        choice = settings.copilot_provider.lower()
        if choice == "local":
            return None, "COPILOT_PROVIDER=local"

        wants_anthropic = choice in ("auto", "anthropic") and settings.anthropic_api_key
        if wants_anthropic:
            return AnthropicProvider(settings.anthropic_api_key or "", settings.anthropic_model,
                                     settings.llm_timeout_s), None

        if choice in ("auto", "openai"):
            if settings.openai_base_url:
                model = settings.openai_model or settings.local_llm_default_model
                return OpenAICompatibleProvider(settings.openai_base_url, settings.openai_api_key or "local", model,
                                                settings.llm_timeout_s), None
            if settings.openai_api_key and settings.openai_model:
                return OpenAICompatibleProvider("https://api.openai.com/v1", settings.openai_api_key,
                                                settings.openai_model, settings.llm_timeout_s), None
            if settings.openai_api_key:
                return None, "OPENAI_API_KEY is set but OPENAI_MODEL is not"
        return None, "no LLM configured (set ANTHROPIC_API_KEY, or OPENAI_BASE_URL for Ollama / LM Studio)"

    def info(self) -> dict:
        if self.provider is None:
            return {"provider": "local-deterministic", "model": None, "reason": self.unavailable_reason}
        return {"provider": self.provider.name, "model": self.provider.model, "reason": None}

    async def chat(self, message: str, history: list[dict], context: ToolContext) -> dict:
        started = time.perf_counter()
        fallback_reason = self.unavailable_reason
        if self.provider is not None:
            try:
                answer, trace = await self.provider.run(SYSTEM_PROMPT, history, message, context)
                return self._reply(answer, trace, self.provider.name, self.provider.model, started, None)
            except (httpx.HTTPError, KeyError, IndexError, ValueError) as error:
                fallback_reason = f"{self.provider.name} call failed: {error}"
                logger.warning("LLM provider failed, answering with the local agent: %s", error)

        reply = await asyncio.to_thread(local_agent.answer, message, context)
        return self._reply(reply.answer, reply.tool_calls, "local-deterministic", None, started, fallback_reason)

    @staticmethod
    def _reply(answer: str, trace: list[dict], provider: str, model: str | None, started: float,
               fallback_reason: str | None) -> dict:
        return {
            "answer": answer,
            "provider": provider,
            "model": model,
            "tool_calls": trace,
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 1),
            "fallback_reason": fallback_reason,
        }
