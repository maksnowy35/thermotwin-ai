"""HTTP contract of the backend: sessions, SSE stream, scenario injection, analyses, copilot, history."""

import json

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

SESSION = "test-session-0001"


@pytest.fixture(scope="module")
def client(tmp_path_factory) -> TestClient:
    database = tmp_path_factory.mktemp("db") / "api.db"
    settings = Settings(database_url=f"sqlite+aiosqlite:///{database}", copilot_provider="local",
                        stream_interval_s=0.05, max_sessions=4)
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def read_frames(client: TestClient, session_id: str, count: int) -> list[dict]:
    frames = []
    with client.stream("GET", f"/api/twin/{session_id}/stream", params={"max_frames": count}) as response:
        assert response.status_code == 200
        for line in response.iter_lines():
            if line.startswith("data:"):
                frames.append(json.loads(line[len("data:"):].strip()))
    return frames


def test_health_and_meta(client):
    assert client.get("/api/health").json()["status"] == "ok"
    meta = client.get("/api/meta").json()
    assert meta["copilot"]["provider"] == "local-deterministic"
    assert meta["rack"]["n_packages"] == 72


def test_open_session_returns_both_controllers(client):
    body = client.post(f"/api/twin/{SESSION}").json()
    plants = body["snapshot"]["plants"]
    assert set(plants) == {"baseline", "mpc"}
    assert plants["baseline"]["t_supply"] == pytest.approx(32.0, abs=0.2)


def test_rejects_malformed_session_id(client):
    assert client.post("/api/twin/bad id!").status_code in (404, 422)
    assert client.post("/api/twin/short").status_code == 422


def test_stream_advances_simulated_time(client):
    client.patch(f"/api/twin/{SESSION}/settings", json={"speed": 40})
    frames = read_frames(client, SESSION, 4)
    assert len(frames) == 4
    times = [frame["t_s"] for frame in frames]
    assert times == sorted(times) and times[-1] > times[0]
    assert frames[-1]["effective_speed"] > 0


def test_scenario_actions_and_validation(client):
    status = client.post(f"/api/twin/{SESSION}/action", json={"action": "burst"}).json()
    assert status["burst"]["phase"] == "scheduled"
    assert client.post(f"/api/twin/{SESSION}/action", json={"action": "meltdown"}).status_code == 422
    assert client.patch(f"/api/twin/{SESSION}/settings", json={"ambient_c": 99}).status_code == 422


def test_cold_plate_blockage_and_manifold_layout(client):
    session = "clog-session-0001"
    client.post(f"/api/twin/{session}")
    status = client.post(f"/api/twin/{session}/action", json={"action": "cold_plate_blockage", "value": 0.6}).json()
    assert status["blocked_cold_plate"] == {"tray": 12, "blocked_pct": 60.0}
    assert client.patch(f"/api/twin/{session}/settings", json={"manifold": "Z"}).json()["scenario"]["manifold"] == "Z"
    assert client.patch(f"/api/twin/{session}/settings", json={"manifold": "X"}).status_code == 422
    plant = client.get(f"/api/twin/{session}/snapshot").json()["plants"]["mpc"]
    assert len(plant["tray_t_chip"]) == len(plant["tray_flow_lpm"]) == 18
    assert 1 <= plant["hottest_tray"] <= 18
    shadow = client.patch(f"/api/twin/{session}/settings", json={"mpc_learning": False}).json()
    assert shadow["mpc_learning"] is False
    assert client.get(f"/api/twin/{session}/snapshot").json()["mpc_learning"] is False
    booster = client.patch(f"/api/twin/{session}/settings", json={"dh_mode": "booster"}).json()
    assert booster["scenario"]["dh_mode"] == "booster"
    assert client.patch(f"/api/twin/{session}/settings", json={"dh_mode": "steam"}).status_code == 422
    aged = client.post(f"/api/twin/{session}/action", json={"action": "tim_aging"}).json()
    assert aged["tim_degradation"] == pytest.approx(0.4)
    cleared = client.post(f"/api/twin/{session}/action", json={"action": "clear_faults"}).json()
    assert cleared["blocked_cold_plate"] is None
    assert cleared["tim_degradation"] == 0.0


def test_annual_report(client):
    body = client.post("/api/annual", json={"dh_mode": "booster", "training_share_pct": 40}).json()
    assert body["spec"]["dh_mode"] == "booster"
    assert len(body["mpc"]["monthly"]["cooling_mwh"]) == 12
    assert body["summary"]["cooling_energy_saving_pct"] > 0.0
    assert client.post("/api/annual", json={"dh_mode": "steam"}).status_code == 422


def test_fault_injection_reaches_anomaly_log(client):
    session = "fault-session-0001"
    client.post(f"/api/twin/{session}")
    client.patch(f"/api/twin/{session}/settings", json={"speed": 60})
    client.post(f"/api/twin/{session}/action", json={"action": "fouling"})
    frames = read_frames(client, session, 14)
    assert frames[-1]["plants"]["baseline"]["fouling_est"] > 0.2
    stored = client.get("/api/anomalies", params={"session_id": session}).json()
    assert any(row["kind"] == "hx_fouling" for row in stored)


def test_pareto_sweep_endpoint(client):
    result = client.post("/api/sweep", json={"flows_lpm": [120, 200, 300], "r_scales": [0.8, 1.2],
                                             "supply_temps_c": [32, 40]}).json()
    assert result["n_points"] == 12
    assert result["frontier"]
    assert client.post("/api/sweep", json={"flows_lpm": [10, 20]}).status_code == 422


def test_counterfactual_endpoint(client):
    result = client.post("/api/counterfactual", json={"pump_efficiency_drop_pct": 30, "duration_s": 180}).json()
    assert set(result["results"]) == {"baseline", "mpc"}
    assert result["results"]["mpc"]["nominal"] is not None


def test_copilot_runs_counterfactual_tool(client):
    reply = client.post("/api/copilot/chat", json={
        "session_id": SESSION,
        "message": "Run a counterfactual: what happens if pump efficiency drops by 30% during a 150 kW burst?",
    }).json()
    assert reply["provider"] == "local-deterministic"
    call = reply["tool_calls"][0]
    assert call["name"] == "run_counterfactual"
    assert call["arguments"] == {"pump_efficiency_drop_pct": 30.0, "burst_level_kw": 150.0}
    assert "Peak junction" in reply["answer"]


def test_copilot_diagnoses_live_twin(client):
    reply = client.post("/api/copilot/chat", json={"session_id": "fault-session-0001",
                                                   "message": "Diagnose the current anomalies"}).json()
    assert reply["tool_calls"][0]["name"] == "diagnose_faults"
    assert "cdu_hx_fouling" in reply["answer"]


def test_runs_are_persisted(client):
    kinds = {run["kind"] for run in client.get("/api/runs").json()}
    assert {"sweep", "counterfactual"} <= kinds
