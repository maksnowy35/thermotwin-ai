"""LLM tool-calling loops over plain HTTP (no vendor SDKs).

* OpenAI-compatible Chat Completions: OpenAI, Ollama (`http://localhost:11434/v1`), LM Studio, vLLM.
* Anthropic Messages API.
Tools run in a worker thread because they are CPU-bound simulations.
"""

import asyncio
import json
import logging
from typing import Protocol

import httpx

from ai.tools import TOOLS, ToolContext, ToolError, compact_for_llm, execute_tool, summarize_tool_result

logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 4
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"


class LlmProvider(Protocol):
    name: str
    model: str

    async def run(self, system: str, history: list[dict], message: str, context: ToolContext) -> tuple[str, list[dict]]:
        ...


async def _run_tool(name: str, raw_args: object, context: ToolContext, trace: list[dict]) -> str:
    args = raw_args if isinstance(raw_args, dict) else {}
    try:
        result, duration_ms = await asyncio.to_thread(execute_tool, name, args, context)
    except ToolError as error:
        trace.append({"name": name, "arguments": args, "summary": f"error: {error}", "result": None,
                      "duration_ms": 0.0})
        return json.dumps({"error": str(error)})
    trace.append({"name": name, "arguments": args, "summary": summarize_tool_result(name, result),
                  "result": result, "duration_ms": round(duration_ms, 1)})
    return json.dumps(compact_for_llm(name, result))


class OpenAICompatibleProvider:
    name = "openai-compatible"

    def __init__(self, base_url: str, api_key: str, model: str, timeout_s: float,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.transport = transport
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s

    async def run(self, system: str, history: list[dict], message: str, context: ToolContext) -> tuple[str, list[dict]]:
        tools = [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                   "parameters": t.parameters}} for t in TOOLS]
        messages: list[dict] = [{"role": "system", "content": system}, *history, {"role": "user", "content": message}]
        trace: list[dict] = []
        headers = {"Authorization": f"Bearer {self.api_key}"}

        async with httpx.AsyncClient(timeout=self.timeout_s, transport=self.transport) as client:
            for round_index in range(MAX_TOOL_ROUNDS + 1):
                payload: dict = {"model": self.model, "messages": messages, "temperature": 0.2}
                if round_index < MAX_TOOL_ROUNDS:
                    payload["tools"] = tools
                response = await client.post(f"{self.base_url}/chat/completions", json=payload, headers=headers)
                response.raise_for_status()
                reply = response.json()["choices"][0]["message"]
                tool_calls = reply.get("tool_calls") or []
                if not tool_calls:
                    return reply.get("content") or "", trace

                messages.append({"role": "assistant", "content": reply.get("content") or "", "tool_calls": tool_calls})
                for call in tool_calls:
                    function = call.get("function", {})
                    try:
                        arguments = json.loads(function.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        arguments = {}
                    content = await _run_tool(function.get("name", ""), arguments, context, trace)
                    messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": content})
        return "The model kept requesting tools without answering.", trace


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str, model: str, timeout_s: float,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.transport = transport
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s

    async def run(self, system: str, history: list[dict], message: str, context: ToolContext) -> tuple[str, list[dict]]:
        tools = [{"name": t.name, "description": t.description, "input_schema": t.parameters} for t in TOOLS]
        messages: list[dict] = [*history, {"role": "user", "content": message}]
        trace: list[dict] = []
        headers = {"x-api-key": self.api_key, "anthropic-version": ANTHROPIC_VERSION}

        async with httpx.AsyncClient(timeout=self.timeout_s, transport=self.transport) as client:
            for round_index in range(MAX_TOOL_ROUNDS + 1):
                payload: dict = {"model": self.model, "max_tokens": 1800, "system": system, "messages": messages}
                if round_index < MAX_TOOL_ROUNDS:
                    payload["tools"] = tools
                response = await client.post(ANTHROPIC_URL, json=payload, headers=headers)
                response.raise_for_status()
                body = response.json()
                blocks = body.get("content", [])
                tool_uses = [block for block in blocks if block.get("type") == "tool_use"]
                if body.get("stop_reason") != "tool_use" or not tool_uses:
                    text = "\n".join(block.get("text", "") for block in blocks if block.get("type") == "text")
                    return text, trace

                messages.append({"role": "assistant", "content": blocks})
                results = []
                for block in tool_uses:
                    content = await _run_tool(block.get("name", ""), block.get("input", {}), context, trace)
                    results.append({"type": "tool_result", "tool_use_id": block.get("id", ""), "content": content})
                messages.append({"role": "user", "content": results})
        return "The model kept requesting tools without answering.", trace
