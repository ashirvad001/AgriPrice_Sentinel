"""Read-only decision tools with explicit evidence sources and no trading actions."""
from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_db
from app.config import get_settings
from app.ml.scenarios import (
    Scenario, Hypothesis, Simulation, WindowPage, Comparison, Ranking, SeriesID, Quote, Mode, Quantity,
)
from app.services.decision_service import simulate_selling_options, replay_windows, compare_mandis


class DecisionRoute(APIRoute):
    """Return field errors without reflecting financial inputs or non-JSON numbers."""
    def get_route_handler(self):
        handle = super().get_route_handler()

        async def validate_request(request: Request) -> Response:
            try:
                return await handle(request)
            except RequestValidationError as exc:
                issues = [{k: err[k] for k in ("loc", "type", "msg")} for err in exc.errors()]
                raise HTTPException(422, issues, headers={"Cache-Control":"no-store"}) from None

        return validate_request


def private(response: Response):
    response.headers["Cache-Control"] = "private, no-store"


router = APIRouter(prefix="/api/v1", tags=["Decision support"], route_class=DecisionRoute,
                   dependencies=[Depends(private)])
DB = Annotated[AsyncSession, Depends(get_db)]


@router.get("/decisions/origins")
async def origins(db: DB, offset: Annotated[int, Query(ge=0, le=100000)] = 0) -> WindowPage:
    return await replay_windows(db, offset)


async def _scenario(db: AsyncSession, request: Scenario, folder: str | None = None) -> Simulation:
    try:
        return await simulate_selling_options(db, request, folder)
    except LookupError:
        raise HTTPException(404, "No matching observed price for this market, date and mode.") from None
    except ValueError:
        raise HTTPException(422, "Check the historical date, market identity and price units.") from None


@router.post("/decisions/simulate")
async def simulate(request: Scenario, db: DB) -> Simulation:
    return await _scenario(db, request, get_settings().DECISION_REPLAY_BUNDLE)


@router.post("/decisions/what-if")
async def what_if(request: Hypothesis, db: DB) -> Simulation:
    return await _scenario(db, request)


@router.get("/markets/compare")
async def compare(db: DB, series_id: SeriesID, quantity_q: Quantity, mode: Mode,
                  origin: date | None = None,
                  quote: Annotated[list[str] | None, Query(max_length=50, description="Repeated JSON Quote objects")] = None,
                  offset: Annotated[int, Query(ge=0, le=100000)] = 0) -> Ranking:
    try:
        req = Comparison(series_id=series_id, quantity_q=quantity_q, mode=mode, origin=origin,
                         quotes=[Quote.model_validate_json(s) for s in quote or []], offset=offset)
        return await compare_mandis(db, req)
    except (ValidationError, ValueError):
        raise HTTPException(422, "Check quote amounts, matching series, comparison mode and date.") from None


@router.post("/markets/compare")
async def compare_costs(request: Comparison, db: DB) -> Ranking:
    """Use the body form to keep private expenses out of query logs."""
    try:
        return await compare_mandis(db, request)
    except ValueError:
        raise HTTPException(422, "Market or quote does not belong to this comparison.") from None
