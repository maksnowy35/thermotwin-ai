"""Copilot: intent parsing of the offline agent and the LLM tool-calling loop against a mocked API."""

import asyncio
import json

import httpx
import pytest

from ai.local_agent import classify_intent, extract_annual_args, extract_counterfactual_args
from ai.providers import AnthropicProvider, OpenAICompatibleProvider
from ai.tools import ToolContext


@pytest.mark.parametrize(
    ("message", "intent"),
    [
        ("What happens if pump efficiency drops by 30% during a 150 kW burst?", "counterfactual"),
        ("Co się stanie, jeśli sprawność pompy spadnie o 30% przy 150 kW?", "counterfactual"),
        ("Diagnose the current anomalies", "diagnose"),
        ("Why is the supply temperature drifting?", "diagnose"),
        ("Show me the Pareto trade-off", "pareto"),
        ("What's the status right now?", "status"),
        ("hello", "help"),
    ],
)
def test_intent_classification(message, intent):
    assert classify_intent(message) == intent


def test_slot_filling_english():
    args = extract_counterfactual_args("what happens if pump efficiency drops by 30% during a 150 kW burst")
    assert args == {"pump_efficiency_drop_pct": 30.0, "burst_level_kw": 150.0}


def test_slot_filling_mixed_faults():
    args = extract_counterfactual_args(
        "Simulate 60% HX fouling and a 20 % pump loss at 120 kW with 35 °C ambient during a heatwave"
    )
    assert args["hx_fouling_pct"] == 60.0
    assert args["pump_efficiency_drop_pct"] == 20.0
    assert args["burst_level_kw"] == 120.0
    assert args["ambient_c"] == 35.0
    assert args["heatwave"] is True


def test_slot_filling_cold_plate_blockage():
    args = extract_counterfactual_args("What if 60 % of one tray's cold-plate channels clog during a 150 kW burst?")
    assert args == {"cold_plate_blockage_pct": 60.0, "burst_level_kw": 150.0}
    assert extract_counterfactual_args("what if a cold plate gets blocked?") == {"cold_plate_blockage_pct": 50.0}
    polish = extract_counterfactual_args("Co się stanie, jeśli 40% kanałów płyty chłodzącej się zatka?")
    assert polish == {"cold_plate_blockage_pct": 40.0}


def test_slot_filling_thermal_interface_aging():
    assert extract_counterfactual_args("What if the thermal paste ages by 60 % during a 150 kW burst?") == {
        "tim_degradation_pct": 60.0, "burst_level_kw": 150.0}
    assert extract_counterfactual_args("What if TIM resistance rises 50 %?") == {"tim_degradation_pct": 50.0}
    polish = extract_counterfactual_args("co jeśli pasta termoprzewodząca się zestarzeje?")
    assert polish == {"tim_degradation_pct": 40.0}
    # "time" is not "TIM"
    same_time = extract_counterfactual_args("pump efficiency drops by 30% at the same time")
    assert same_time == {"pump_efficiency_drop_pct": 30.0}


def test_annual_questions_route_to_the_annual_report():
    assert classify_intent("What would a booster heat pump earn over a year?") == "annual"
    assert extract_annual_args("annual pPUE with 60 % training and a heat pump") == {
        "dh_mode": "booster", "training_share_pct": 60.0}
    assert extract_annual_args("Ile ciepła sprzedamy w roku?") == {"dh_mode": "direct"}


def test_slot_filling_polish():
    args = extract_counterfactual_args("co się stanie jeśli sprawność pompy spadnie o 30% przy 150 kW")
    assert args == {"pump_efficiency_drop_pct": 30.0, "burst_level_kw": 150.0}


def _openai_mock() -> httpx.MockTransport:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        body = json.loads(request.content)
        if calls["count"] == 1:
            assert {tool["function"]["name"] for tool in body["tools"]} >= {"run_counterfactual", "diagnose_faults"}
            return httpx.Response(200, json={"choices": [{"message": {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": "call_1", "type": "function", "function": {
                    "name": "run_pareto_sweep", "arguments": json.dumps({"supply_temps_c": [34, 40]})}}],
            }}]})
        tool_message = body["messages"][-1]
        assert tool_message["role"] == "tool" and "knee" in json.loads(tool_message["content"])
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "Knee found."}}]})

    return httpx.MockTransport(handler)


def test_openai_compatible_tool_loop_executes_real_tool():
    provider = OpenAICompatibleProvider("http://localhost:11434/v1", "ollama", "qwen3.5:9b", 30.0,
                                        transport=_openai_mock())
    answer, trace = asyncio.run(provider.run("system", [], "Which flow should I run?", ToolContext(twin=None)))
    assert answer == "Knee found."
    assert trace[0]["name"] == "run_pareto_sweep"
    assert trace[0]["result"]["knee"] is not None


def test_anthropic_tool_loop_reports_tool_errors_to_model():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if len(body["messages"]) == 1:
            return httpx.Response(200, json={"stop_reason": "tool_use", "content": [
                {"type": "tool_use", "id": "tu_1", "name": "get_live_telemetry", "input": {}}]})
        tool_result = body["messages"][-1]["content"][0]
        assert tool_result["type"] == "tool_result" and "error" in json.loads(tool_result["content"])
        return httpx.Response(200, json={"stop_reason": "end_turn",
                                         "content": [{"type": "text", "text": "No live session attached."}]})

    provider = AnthropicProvider("test-key", "claude-sonnet-5-5", 30.0, transport=httpx.MockTransport(handler))
    answer, trace = asyncio.run(provider.run("system", [], "status?", ToolContext(twin=None)))
    assert answer == "No live session attached."
    assert trace[0]["summary"].startswith("error")
