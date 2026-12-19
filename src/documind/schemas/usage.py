from pydantic import BaseModel

from documind.db.models.usage_event import UsageKind


class UsageTotals(BaseModel):
    events: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float


class UsageByKindModel(BaseModel):
    kind: UsageKind
    model: str
    events: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float


class UsageDay(BaseModel):
    date: str
    events: int = 0
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float


class UsageSummaryResponse(BaseModel):
    days: int
    totals: UsageTotals
    by_kind_model: list[UsageByKindModel]
    daily: list[UsageDay]
    documents: int
    ready_documents: int = 0
    conversations: int
    avg_latency_ms: int | None = None
