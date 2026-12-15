from fastapi import APIRouter, Request

from ai.tools import ToolContext
from app.schemas import CopilotRequest
from db import repository

router = APIRouter(prefix="/api/copilot", tags=["copilot"])


@router.get("/info")
async def info(request: Request) -> dict:
    return request.app.state.copilot.info()


@router.post("/chat")
async def chat(request: Request, body: CopilotRequest) -> dict:
    twin = request.app.state.twins.get(body.session_id) if body.session_id else None
    history = [turn.model_dump() for turn in body.history]
    reply = await request.app.state.copilot.chat(body.message, history, ToolContext(twin=twin))
    for call in reply["tool_calls"]:
        if call["name"] == "run_counterfactual" and call["result"]:
            await repository.save_run(request.app.state.db, body.session_id or "copilot", "counterfactual",
                                      call["result"]["spec"]["duration_s"],
                                      {"spec": call["result"]["spec"], "summary": call["summary"]})
    return reply
