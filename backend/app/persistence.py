import asyncio

from db import repository
from db.database import Database
from sim.twin import TwinSession

MIN_SECONDS_TO_PERSIST = 30.0


async def persist_twin_summaries(db: Database, twins: list[TwinSession]) -> None:
    """Store a run summary for every closed session that actually ran for a while."""
    for twin in twins:
        if twin.t_s < MIN_SECONDS_TO_PERSIST:
            continue
        summary = await asyncio.to_thread(twin.summary)
        await repository.save_run(db, twin.id, "live", twin.t_s, summary)
