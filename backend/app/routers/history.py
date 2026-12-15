from typing import Annotated

from fastapi import APIRouter, Query, Request

from db import repository

router = APIRouter(prefix="/api", tags=["history"])


@router.get("/runs")
async def runs(
    request: Request,
    session_id: Annotated[str | None, Query(max_length=64)] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[dict]:
    return await repository.list_runs(request.app.state.db, session_id, limit)


@router.get("/anomalies")
async def anomalies(
    request: Request,
    session_id: Annotated[str | None, Query(max_length=64)] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 200,
) -> list[dict]:
    return await repository.list_anomalies(request.app.state.db, session_id, limit)
