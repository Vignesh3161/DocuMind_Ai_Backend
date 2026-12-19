"""Per-user usage and cost aggregation."""

from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta
from decimal import Decimal

from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from documind.db.models.conversation import Conversation, Message, MessageRole
from documind.db.models.document import Document, DocumentStatus
from documind.db.models.usage_event import UsageEvent, UsageKind
from documind.db.models.user import User


@dataclass(frozen=True, slots=True)
class UsageTotals:
    events: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float


@dataclass(frozen=True, slots=True)
class UsageByKindModel:
    kind: UsageKind
    model: str
    events: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float


@dataclass(frozen=True, slots=True)
class UsageDay:
    date: str
    events: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float


@dataclass(frozen=True, slots=True)
class UsageSummary:
    days: int
    totals: UsageTotals
    by_kind_model: list[UsageByKindModel]
    daily: list[UsageDay]
    documents: int
    ready_documents: int
    conversations: int
    avg_latency_ms: int | None


def _money(value: Decimal | int | float | None) -> float:
    return round(float(value or 0), 6)


async def get_usage_summary(
    db: AsyncSession,
    user: User,
    *,
    days: int = 30,
    tz_offset_minutes: int = 0,
) -> UsageSummary:
    offset_minutes = max(-720, min(840, int(tz_offset_minutes)))
    now_local = datetime.now(UTC) + timedelta(minutes=offset_minutes)
    end_day = now_local.date()
    start_day = end_day - timedelta(days=days - 1)
    since = datetime.combine(start_day, time.min, tzinfo=UTC) - timedelta(
        minutes=offset_minutes
    )
    conditions = (UsageEvent.user_id == user.id, UsageEvent.created_at >= since)

    grouped = (
        await db.execute(
            select(
                UsageEvent.kind,
                UsageEvent.model,
                func.count(UsageEvent.id),
                func.coalesce(func.sum(UsageEvent.prompt_tokens), 0),
                func.coalesce(func.sum(UsageEvent.completion_tokens), 0),
                func.coalesce(func.sum(UsageEvent.cost_usd), 0),
            )
            .where(*conditions)
            .group_by(UsageEvent.kind, UsageEvent.model)
            .order_by(func.coalesce(func.sum(UsageEvent.cost_usd), 0).desc())
        )
    ).all()

    dialect = db.get_bind().dialect.name
    if offset_minutes == 0:
        day_column = func.date(UsageEvent.created_at)
    elif dialect == "postgresql":
        # offset_minutes is bounded to [-720, 840], so inline interval is safe.
        day_column = func.date(
            UsageEvent.created_at + text(f"INTERVAL '{offset_minutes} minutes'")
        )
    else:
        day_column = func.date(UsageEvent.created_at, f"{offset_minutes:+d} minutes")

    daily_rows = (
        await db.execute(
            select(
                day_column,
                func.count(UsageEvent.id),
                func.coalesce(func.sum(UsageEvent.prompt_tokens), 0),
                func.coalesce(func.sum(UsageEvent.completion_tokens), 0),
                func.coalesce(func.sum(UsageEvent.cost_usd), 0),
            )
            .where(*conditions)
            .group_by(day_column)
            .order_by(day_column)
        )
    ).all()

    counts_row = (
        await db.execute(
            select(
                select(func.count(Document.id))
                .where(Document.user_id == user.id)
                .scalar_subquery(),
                select(func.count(Document.id))
                .where(
                    Document.user_id == user.id,
                    Document.status == DocumentStatus.COMPLETED,
                )
                .scalar_subquery(),
                select(func.count(Conversation.id))
                .where(Conversation.user_id == user.id)
                .scalar_subquery(),
                select(func.avg(Message.latency_ms))
                .join(Conversation, Conversation.id == Message.conversation_id)
                .where(
                    Conversation.user_id == user.id,
                    Message.role == MessageRole.ASSISTANT,
                    Message.latency_ms.is_not(None),
                    Message.latency_ms > 0,
                    Message.created_at >= since,
                )
                .scalar_subquery(),
            )
        )
    ).one()

    total_events = 0
    total_prompt = 0
    total_completion = 0
    total_cost = Decimal("0")
    by_kind_model: list[UsageByKindModel] = []
    for row in grouped:
        events = int(row[2])
        prompt_tokens = int(row[3])
        completion_tokens = int(row[4])
        cost_decimal = Decimal(str(row[5] or 0))
        total_events += events
        total_prompt += prompt_tokens
        total_completion += completion_tokens
        total_cost += cost_decimal
        by_kind_model.append(
            UsageByKindModel(
                kind=row[0],
                model=row[1],
                events=events,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=_money(cost_decimal),
            )
        )

    daily_map = {
        str(row[0]): UsageDay(
            date=str(row[0]),
            events=int(row[1]),
            prompt_tokens=int(row[2]),
            completion_tokens=int(row[3]),
            cost_usd=_money(row[4]),
        )
        for row in daily_rows
    }
    daily = [
        daily_map.get(
            (day := (start_day + timedelta(days=offset)).isoformat()),
            UsageDay(
                date=day,
                events=0,
                prompt_tokens=0,
                completion_tokens=0,
                cost_usd=0.0,
            ),
        )
        for offset in range(days)
    ]

    avg_latency_raw = counts_row[3]
    avg_latency_ms = round(float(avg_latency_raw)) if avg_latency_raw is not None else None

    return UsageSummary(
        days=days,
        totals=UsageTotals(
            events=total_events,
            prompt_tokens=total_prompt,
            completion_tokens=total_completion,
            cost_usd=_money(total_cost),
        ),
        by_kind_model=by_kind_model,
        daily=daily,
        documents=int(counts_row[0] or 0),
        ready_documents=int(counts_row[1] or 0),
        conversations=int(counts_row[2] or 0),
        avg_latency_ms=avg_latency_ms,
    )
