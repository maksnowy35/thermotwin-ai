"""Batch analyses: Pareto sweep and standalone counterfactual runs."""

import asyncio

from fastapi import APIRouter, Request

from app.schemas import CounterfactualRequest, SweepRequest
from db import repository
from sim.counterfactual import CounterfactualSpec, run_counterfactual
from sim.pareto import SweepSpec, run_pareto_sweep

router = APIRouter(prefix="/api", tags=["analysis"])


@router.post("/sweep")
async def pareto_sweep(request: Request, body: SweepRequest) -> dict:
    defaults = SweepSpec()
    spec = SweepSpec(
        flows_lpm=tuple(body.flows_lpm) if body.flows_lpm else defaults.flows_lpm,
        r_scales=tuple(body.r_scales) if body.r_scales else defaults.r_scales,
        supply_temps_c=tuple(body.supply_temps_c) if body.supply_temps_c else defaults.supply_temps_c,
        base_load_kw=body.base_load_kw,
        burst_kw=body.burst_kw,
        ambient_c=body.ambient_c,
        rh_pct=body.rh_pct,
    )
    result = await asyncio.to_thread(run_pareto_sweep, spec)
    knee = result["points"][result["knee"]] if result["knee"] is not None else None
    await repository.save_run(request.app.state.db, "sweep", "sweep", spec.duration_s,
                              {"n_points": result["n_points"], "knee": knee, "request": body.model_dump()})
    return result


@router.post("/counterfactual")
async def counterfactual(request: Request, body: CounterfactualRequest) -> dict:
    spec = CounterfactualSpec(**body.model_dump())
    result = await asyncio.to_thread(run_counterfactual, spec)
    compact = {name: {label: {k: v for k, v in run.items() if k != "series"} if run else None
                      for label, run in runs.items()} for name, runs in result["results"].items()}
    await repository.save_run(request.app.state.db, "counterfactual", "counterfactual", spec.duration_s,
                              {"spec": result["spec"], "results": compact})
    return result
