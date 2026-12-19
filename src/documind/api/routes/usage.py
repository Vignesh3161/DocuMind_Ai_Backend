from typing import Annotated

from fastapi import APIRouter, Query, Request

from documind.api.deps import CurrentUser, DbSession
from documind.core.rate_limit import limiter
from documind.schemas.usage import (
    UsageByKindModel,
    UsageDay,
    UsageSummaryResponse,
    UsageTotals,
)
from documind.services import usage_service

router = APIRouter(prefix="/api/usage", tags=["usage"])


@router.get("/summary", response_model=UsageSummaryResponse, summary="Usage and cost summary")
@limiter.limit("60/minute")
async def usage_summary(
    request: Request,
    current_user: CurrentUser,
    db: DbSession,
    days: Annotated[int, Query(ge=1, le=365, description="Look-back window in days")] = 30,
    tz_offset_minutes: Annotated[
        int,
        Query(ge=-720, le=840, description="Client UTC offset in minutes"),
    ] = 0,
) -> UsageSummaryResponse:
    summary = await usage_service.get_usage_summary(
        db,
        current_user,
        days=days,
        tz_offset_minutes=tz_offset_minutes,
    )
    return UsageSummaryResponse(
        days=summary.days,
        totals=UsageTotals(
            events=summary.totals.events,
            prompt_tokens=summary.totals.prompt_tokens,
            completion_tokens=summary.totals.completion_tokens,
            cost_usd=summary.totals.cost_usd,
        ),
        by_kind_model=[
            UsageByKindModel(
                kind=entry.kind,
                model=entry.model,
                events=entry.events,
                prompt_tokens=entry.prompt_tokens,
                completion_tokens=entry.completion_tokens,
                cost_usd=entry.cost_usd,
            )
            for entry in summary.by_kind_model
        ],
        daily=[
            UsageDay(
                date=entry.date,
                events=entry.events,
                prompt_tokens=entry.prompt_tokens,
                completion_tokens=entry.completion_tokens,
                cost_usd=entry.cost_usd,
            )
            for entry in summary.daily
        ],
        documents=summary.documents,
        ready_documents=summary.ready_documents,
        conversations=summary.conversations,
        avg_latency_ms=summary.avg_latency_ms,
    )
