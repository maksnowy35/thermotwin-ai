from sqlalchemy import select

from db.database import Database
from db.models import AnomalyRecord, SimulationRun


async def save_run(db: Database, session_id: str, kind: str, sim_duration_s: float, summary: dict) -> int:
    async with db.sessions() as session:
        run = SimulationRun(session_id=session_id, kind=kind, sim_duration_s=sim_duration_s, summary=summary)
        session.add(run)
        await session.commit()
        return run.id


async def save_anomalies(db: Database, session_id: str, events: list[dict]) -> None:
    if not events:
        return
    async with db.sessions() as session:
        session.add_all(
            AnomalyRecord(
                session_id=session_id,
                t_s=event["t_s"],
                controller=event["controller"],
                kind=event["kind"],
                severity=event["severity"],
                state=event["state"],
                message=event["message"],
                value=event["value"],
            )
            for event in events
        )
        await session.commit()


async def list_runs(db: Database, session_id: str | None = None, limit: int = 50) -> list[dict]:
    query = select(SimulationRun).order_by(SimulationRun.id.desc()).limit(limit)
    if session_id:
        query = query.where(SimulationRun.session_id == session_id)
    async with db.sessions() as session:
        rows = (await session.scalars(query)).all()
    return [
        {
            "id": row.id,
            "session_id": row.session_id,
            "kind": row.kind,
            "created_at": row.created_at.isoformat(),
            "sim_duration_s": row.sim_duration_s,
            "summary": row.summary,
        }
        for row in rows
    ]


async def list_anomalies(db: Database, session_id: str | None = None, limit: int = 200) -> list[dict]:
    query = select(AnomalyRecord).order_by(AnomalyRecord.id.desc()).limit(limit)
    if session_id:
        query = query.where(AnomalyRecord.session_id == session_id)
    async with db.sessions() as session:
        rows = (await session.scalars(query)).all()
    return [
        {
            "id": row.id,
            "session_id": row.session_id,
            "created_at": row.created_at.isoformat(),
            "t_s": row.t_s,
            "controller": row.controller,
            "kind": row.kind,
            "severity": row.severity,
            "state": row.state,
            "message": row.message,
            "value": row.value,
        }
        for row in rows
    ]
