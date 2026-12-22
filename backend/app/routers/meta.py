from dataclasses import asdict

from fastapi import APIRouter, Request

from physics.params import DEFAULT_PARAMS

router = APIRouter(prefix="/api", tags=["meta"])
VERSION = "0.2.0"


@router.get("/health")
async def health(request: Request) -> dict:
    return {"status": "ok", "sessions": request.app.state.twins.count, "version": VERSION}


@router.get("/meta")
async def meta(request: Request) -> dict:
    params = DEFAULT_PARAMS
    return {
        "app": request.app.state.settings.app_name,
        "version": VERSION,
        "copilot": request.app.state.copilot.info(),
        "controllers": [
            {"id": "baseline", "label": "Baseline PID", "description": "Fixed 32 °C supply, constant 3 bar pump head"},
            {"id": "mpc", "label": "AI MPC",
             "description": "240 s look-ahead, co-optimises flow and supply temperature"},
        ],
        "rack": asdict(params.rack),
        "manifold": asdict(params.manifold),
        "economics": asdict(params.economics),
        "chiller": asdict(params.chiller),
        "district_heating": asdict(params.district_heating),
    }
