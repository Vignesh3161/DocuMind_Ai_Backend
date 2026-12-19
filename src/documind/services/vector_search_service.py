"""Hybrid retrieval over document chunks.

The pipeline is:

1. **Vector search** — pgvector cosine distance on PostgreSQL (HNSW), or an
   in-process cosine ranking on SQLite for tests.
2. **Lexical search** — PostgreSQL full-text search, or a token-overlap
   fallback on SQLite.
3. **Fusion** — Reciprocal Rank Fusion (RRF, k=60 by default) combines both
   rankings without needing to calibrate incomparable score scales.
4. **Reranking** — a cheap local reranker rewards query-term coverage and
   exact phrase matches before the final top-k cut.

All steps stay scoped to the caller's `user_id`, optional document ids and
`COMPLETED` documents.
"""

import math
import re
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, cast

from sqlalchemy import func, literal_column, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from documind.core.config import get_settings
from documind.db.models.document import Document, DocumentStatus
from documind.db.models.document_chunk import DocumentChunk
from documind.db.models.usage_event import UsageEvent, UsageKind
from documind.db.models.user import User
from documind.services.embedding_service import EmbeddingError, embed_texts, estimate_cost_usd

settings = get_settings()

_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)


@dataclass(frozen=True, slots=True)
class SearchHit:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    file_name: str
    page_start: int
    page_end: int
    content: str
    token_count: int
    score: float
    vector_score: float | None = None
    lexical_score: float | None = None


@dataclass(slots=True)
class _Candidate:
    chunk: DocumentChunk
    file_name: str
    score: float
    vector_score: float = 0.0
    lexical_score: float = 0.0


def _terms(value: str) -> list[str]:
    return _WORD.findall(value.lower())


def _content_terms(value: str) -> list[str]:
    return [term for term in _terms(value) if term not in _STOPWORDS]


def _cosine(left: list[float], right: list[float]) -> float:
    if left is None or right is None:
        return 0.0
    if len(left) != len(right) or len(left) == 0:
        return 0.0
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for a, b in zip(left, right, strict=True):
        dot += a * b
        left_norm += a * a
        right_norm += b * b
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / math.sqrt(left_norm * right_norm)


def lexical_score(query: str, content: str) -> float:
    """A small, deterministic term-coverage score used on SQLite/test data."""
    query_terms = set(_content_terms(query))
    if not query_terms:
        return 0.0

    counts = Counter(_content_terms(content))
    matched = sum(1 for term in query_terms if counts[term])
    coverage = matched / len(query_terms)
    density = sum(counts[term] for term in query_terms) / max(1, sum(counts.values()))
    return 0.75 * coverage + 0.25 * min(1.0, density * 20.0)


def _term_coverage(query: str, content: str) -> float:
    query_terms = set(_content_terms(query))
    if not query_terms:
        return 0.0
    content_terms = set(_content_terms(content))
    return len(query_terms & content_terms) / len(query_terms)


def _phrase_match(query: str, content: str) -> float:
    phrase = " ".join(_content_terms(query))
    if not phrase:
        return 0.0
    return 1.0 if phrase in " ".join(_content_terms(content)) else 0.0


def _mmr(
    candidates: list[_Candidate],
    top_k: int,
    lambda_: float,
) -> list[_Candidate]:
    """Maximal Marginal Relevance: relevance minus redundancy."""
    if top_k <= 0:
        return []

    selected: list[_Candidate] = []
    remaining = list(candidates)

    while remaining and len(selected) < top_k:
        best_index = 0
        best_value: float | None = None

        for index, candidate in enumerate(remaining):
            redundancy = 0.0
            if selected:
                candidate_embedding = candidate.chunk.embedding
                redundancy = max(
                    _cosine(
                        candidate_embedding if candidate_embedding is not None else [],
                        chosen.chunk.embedding
                        if chosen.chunk.embedding is not None
                        else [],
                    )
                    for chosen in selected
                )
            value = lambda_ * candidate.score - (1.0 - lambda_) * redundancy
            if best_value is None or value > best_value:
                best_index = index
                best_value = value

        selected.append(remaining.pop(best_index))

    return selected


def _fuse_rrf(
    vector_candidates: list[_Candidate],
    lexical_candidates: list[_Candidate],
    *,
    k: int,
    limit: int,
) -> list[_Candidate]:
    """Reciprocal Rank Fusion, normalised so a rank-1/rank-1 hit scores 1.0."""
    scores: dict[uuid.UUID, float] = defaultdict(float)
    by_id: dict[uuid.UUID, _Candidate] = {}

    for ranking in (vector_candidates, lexical_candidates):
        for rank, candidate in enumerate(ranking, start=1):
            key = candidate.chunk.id
            scores[key] += 1.0 / (k + rank)
            existing = by_id.get(key)
            if existing is None:
                by_id[key] = _Candidate(
                    chunk=candidate.chunk,
                    file_name=candidate.file_name,
                    score=0.0,
                    vector_score=candidate.vector_score,
                    lexical_score=candidate.lexical_score,
                )
            else:
                existing.vector_score = max(existing.vector_score, candidate.vector_score)
                existing.lexical_score = max(
                    existing.lexical_score, candidate.lexical_score
                )

    max_possible = 2.0 / (k + 1)
    fused = [
        _Candidate(
            chunk=candidate.chunk,
            file_name=candidate.file_name,
            score=min(1.0, scores[candidate.chunk.id] / max_possible),
            vector_score=candidate.vector_score,
            lexical_score=candidate.lexical_score,
        )
        for candidate in by_id.values()
    ]
    fused.sort(key=lambda item: item.score, reverse=True)
    return fused[:limit]


def rerank_candidates(
    query: str,
    candidates: list[_Candidate],
    *,
    limit: int,
) -> list[_Candidate]:
    """Cheap local reranker: fused relevance + term coverage + phrase match."""
    reranked: list[_Candidate] = []
    for candidate in candidates[:limit]:
        coverage = _term_coverage(query, candidate.chunk.content)
        phrase = _phrase_match(query, candidate.chunk.content)
        score = 0.55 * candidate.score + 0.35 * coverage + 0.10 * phrase
        reranked.append(
            _Candidate(
                chunk=candidate.chunk,
                file_name=candidate.file_name,
                score=min(1.0, score),
                vector_score=candidate.vector_score,
                lexical_score=candidate.lexical_score,
            )
        )
    reranked.sort(key=lambda item: item.score, reverse=True)
    return reranked


def _to_hit(candidate: _Candidate) -> SearchHit:
    chunk = candidate.chunk
    return SearchHit(
        chunk_id=chunk.id,
        document_id=chunk.document_id,
        file_name=candidate.file_name,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        content=chunk.content,
        token_count=chunk.token_count,
        score=round(candidate.score, 6),
        vector_score=round(candidate.vector_score, 6),
        lexical_score=round(candidate.lexical_score, 6),
    )


def _conditions(
    user: User,
    document_ids: list[uuid.UUID] | None,
) -> list[Any]:
    conditions: list[Any] = [
        DocumentChunk.user_id == user.id,
        DocumentChunk.embedding.is_not(None),
        Document.status == DocumentStatus.COMPLETED,
    ]
    if document_ids is not None:
        conditions.append(DocumentChunk.document_id.in_(document_ids))
    return conditions


async def _load_vector_candidates(
    db: AsyncSession,
    user: User,
    query_vector: list[float],
    *,
    document_ids: list[uuid.UUID] | None,
    limit: int,
) -> list[_Candidate]:
    conditions = _conditions(user, document_ids)
    dialect = db.get_bind().dialect.name

    if dialect == "postgresql":
        # pgvector defaults hnsw.ef_search to 40; only override when configured differently.
        if int(settings.hnsw_ef_search) != 40:
            await db.execute(
                text(f"SET LOCAL hnsw.ef_search = {int(settings.hnsw_ef_search)}")
            )
        embedding = cast(Any, DocumentChunk.embedding)
        distance = embedding.cosine_distance(query_vector).label("distance")
        statement = (
            select(DocumentChunk, Document.file_name, distance)
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(*conditions)
            .order_by(distance)
            .limit(limit)
        )
        rows = (await db.execute(statement)).all()
        return [
            _Candidate(
                chunk=row[0],
                file_name=row[1],
                score=1.0 - float(row[2]),
                vector_score=1.0 - float(row[2]),
            )
            for row in rows
        ]

    # SQLite (tests) has no pgvector operators. Rank in Python instead.
    statement = (
        select(DocumentChunk, Document.file_name)
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(*conditions)
    )
    rows = (await db.execute(statement)).all()
    candidates = [
        _Candidate(
            chunk=row[0],
            file_name=row[1],
            score=_cosine(query_vector, row[0].embedding or []),
            vector_score=_cosine(query_vector, row[0].embedding or []),
        )
        for row in rows
    ]
    candidates.sort(key=lambda item: item.score, reverse=True)
    return candidates[:limit]


async def _load_lexical_candidates(
    db: AsyncSession,
    user: User,
    query: str,
    *,
    document_ids: list[uuid.UUID] | None,
    limit: int,
) -> list[_Candidate]:
    conditions = _conditions(user, document_ids)
    dialect = db.get_bind().dialect.name

    if dialect == "postgresql":
        tsquery = func.websearch_to_tsquery("english", query)
        # Use the same literal expression as the GIN index (0010) so PostgreSQL
        # can use the index instead of recomputing the tsvector per row.
        vector = func.to_tsvector(
            literal_column("'english'::regconfig"), DocumentChunk.content
        )
        rank = func.ts_rank_cd(vector, tsquery).label("rank")
        statement = (
            select(DocumentChunk, Document.file_name, rank)
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(*conditions, vector.op("@@")(tsquery))
            .order_by(rank.desc())
            .limit(limit)
        )
        rows = (await db.execute(statement)).all()
        return [
            _Candidate(
                chunk=row[0],
                file_name=row[1],
                score=float(row[2]),
                lexical_score=float(row[2]),
            )
            for row in rows
        ]

    statement = (
        select(DocumentChunk, Document.file_name)
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(*conditions)
    )
    rows = (await db.execute(statement)).all()
    candidates = []
    for row in rows:
        score = lexical_score(query, row[0].content)
        candidates.append(
            _Candidate(
                chunk=row[0],
                file_name=row[1],
                score=score,
                lexical_score=score,
            )
        )
    candidates = [candidate for candidate in candidates if candidate.score > 0.0]
    candidates.sort(key=lambda item: item.score, reverse=True)
    return candidates[:limit]


async def _record_query_usage(
    db: AsyncSession,
    user: User,
    *,
    model: str,
    tokens: int,
    commit: bool = True,
) -> None:
    db.add(
        UsageEvent(
            user_id=user.id,
            kind=UsageKind.EMBEDDING,
            model=model,
            prompt_tokens=tokens,
            completion_tokens=0,
            cost_usd=estimate_cost_usd(tokens, model=model),
        )
    )
    if commit:
        await db.commit()


async def search_chunks(
    db: AsyncSession,
    user: User,
    *,
    query: str,
    top_k: int,
    min_similarity: float,
    document_ids: list[uuid.UUID] | None = None,
    mmr_lambda: float | None = None,
    hybrid: bool | None = None,
    rerank: bool | None = None,
    commit_usage: bool = True,
) -> tuple[list[SearchHit], int]:
    """Embed a query and return the best matching chunks for this user."""
    embedding = await embed_texts([query])
    if len(embedding.vectors) != 1:
        raise EmbeddingError("The embedding provider returned an unexpected number of vectors")

    use_hybrid = settings.hybrid_search_enabled if hybrid is None else hybrid
    use_rerank = settings.rerank_enabled if rerank is None else rerank

    limit = max(settings.retrieval_candidate_limit, top_k)
    vector_candidates = await _load_vector_candidates(
        db,
        user,
        embedding.vectors[0],
        document_ids=document_ids,
        limit=limit,
    )
    vector_candidates = [
        candidate
        for candidate in vector_candidates
        if candidate.score >= min_similarity
    ]

    if use_hybrid:
        lexical_candidates = await _load_lexical_candidates(
            db,
            user,
            query,
            document_ids=document_ids,
            limit=max(settings.lexical_candidate_limit, top_k),
        )
        candidates = _fuse_rrf(
            vector_candidates,
            lexical_candidates,
            k=settings.rrf_k,
            limit=limit,
        )
    else:
        candidates = vector_candidates[:limit]

    if use_rerank and candidates:
        candidates = rerank_candidates(
            query,
            candidates,
            limit=max(settings.rerank_candidate_limit, top_k),
        )

    if mmr_lambda is not None:
        candidates = _mmr(candidates, top_k, mmr_lambda)
    else:
        candidates = candidates[:top_k]

    await _record_query_usage(
        db,
        user,
        model=embedding.model,
        tokens=embedding.prompt_tokens,
        commit=commit_usage,
    )
    return [_to_hit(candidate) for candidate in candidates], embedding.prompt_tokens
