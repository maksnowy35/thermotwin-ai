"""Live twin sessions: open, stream telemetry over SSE, inject scenarios, change settings, reset."""

import asyncio
import json
import logging
import uuid
from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Query, Request
from sse_starlette.sse import EventSourceResponse

from app.persistence import persist_twin_summaries
from app.schemas import SESSION_ID_PATTERN, ActionRequest, SettingsRequest
from db import repository
from sim.twin import TwinSession

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/twin", tags=["twin"])
SessionId = Annotated[str, Path(pattern=SESSION_ID_PATTERN)]


async def open_twin(request: Request, session_id: str) -> TwinSession:
    twin, evicted = await asyncio.to_thread(request.app.state.twins.get_or_create, session_id)
    await persist_twin_summaries(request.app.state.db, evicted)
    return twin


def existing_twin(request: Request, session_id: str) -> TwinSession:
    twin = request.app.state.twins.get(session_id)
    if twin is None:
        raise HTTPException(status_code=404, detail="session not found; open it with POST /api/twin/{id} first")
    return twin


@router.post("/{session_id}")
async def open_session(request: Request, session_id: SessionId) -> dict:
    twin = await open_twin(request, session_id)
    snapshot = await asyncio.to_thread(twin.snapshot)
    return {"snapshot": snapshot, "history": list(twin.history), "anomalies": list(twin.anomalies)}


@router.get("/{session_id}/snapshot")
async def snapshot(request: Request, session_id: SessionId) -> dict:
    return await asyncio.to_thread(existing_twin(request, session_id).snapshot)


@router.get("/{session_id}/summary")
async def summary(request: Request, session_id: SessionId) -> dict:
    return await asyncio.to_thread(existing_twin(request, session_id).summary)


@router.post("/{session_id}/action")
async def apply_action(request: Request, session_id: SessionId, body: ActionRequest) -> dict:
    twin = existing_twin(request, session_id)
    return await asyncio.to_thread(twin.apply_action, body.action, body.value)


@router.patch("/{session_id}/settings")
async def update_settings(request: Request, session_id: SessionId, body: SettingsRequest) -> dict:
    twin = existing_twin(request, session_id)
    await asyncio.to_thread(
        twin.update_settings, body.base_load_kw, body.ambient_c, body.rh_pct, body.speed, body.manifold,
        body.mpc_learning, body.dh_mode,
    )
    return {"speed": twin.speed, "scenario": twin.scenario.status(twin.t_s), "mpc_learning": twin.mpc_learning}


@router.post("/{session_id}/reset")
async def reset(request: Request, session_id: SessionId) -> dict:
    previous, fresh = await asyncio.to_thread(request.app.state.twins.replace, session_id)
    if previous is not None:
        await persist_twin_summaries(request.app.state.db, [previous])
    return {"snapshot": await asyncio.to_thread(fresh.snapshot), "history": [], "anomalies": []}


@router.get("/{session_id}/stream")
async def stream(
    request: Request,
    session_id: SessionId,
    max_frames: Annotated[int | None, Query(ge=1, le=100_000)] = None,
) -> EventSourceResponse:
    twin = await open_twin(request, session_id)
    settings = request.app.state.settings
    manager = request.app.state.twins
    db = request.app.state.db
    token = uuid.uuid4().hex

    async def frames():
        loop = asyncio.get_running_loop()
        interval = settings.stream_interval_s
        budget_s = settings.cpu_budget_fraction * interval
        governor = 1.0
        sent = 0
        try:
            while max_frames is None or sent < max_frames:
                if await request.is_disconnected():
                    break
                started = loop.time()
                driving = manager.claim_driver(session_id, token)
                if driving:
                    sim_dt = min(twin.speed, settings.max_speed) * interval * governor
                    frame = await asyncio.to_thread(twin.advance, sim_dt)
                    compute_s = loop.time() - started
                    # slow simulated time down instead of falling behind wall-clock (0.1-CPU free tiers)
                    if compute_s > budget_s:
                        governor = max(0.05, governor * budget_s / compute_s)
                    elif compute_s < 0.5 * budget_s:
                        governor = min(1.0, governor * 1.1)
                    if frame["events"]:
                        await repository.save_anomalies(db, session_id, frame["events"])
                else:
                    frame = await asyncio.to_thread(twin.snapshot)
                frame["effective_speed"] = round(twin.speed * governor, 2) if driving else 0.0
                sent += 1
                yield {"event": "frame", "data": json.dumps(frame)}
                await asyncio.sleep(max(0.0, interval - (loop.time() - started)))
        finally:
            manager.release_driver(session_id, token)

    return EventSourceResponse(frames(), ping=15)
