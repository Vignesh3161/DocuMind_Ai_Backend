from fastapi import APIRouter, Request

from documind.api.deps import CurrentUser, DbSession
from documind.core.config import get_settings
from documind.core.exceptions import AppError
from documind.core.rate_limit import limiter
from documind.schemas.search import SearchRequest, SearchResponse, SearchResult
from documind.services import vector_search_service
from documind.services.embedding_service import EmbeddingError

router = APIRouter(prefix="/api/search", tags=["search"])
settings = get_settings()


@router.post("", response_model=SearchResponse, summary="Semantic search over your documents")
@limiter.limit("60/minute")
async def search_documents(
    request: Request,
    payload: SearchRequest,
    current_user: CurrentUser,
    db: DbSession,
) -> SearchResponse:
    min_similarity = (
        payload.min_similarity
        if payload.min_similarity is not None
        else settings.retrieval_min_similarity
    )
    hybrid = settings.hybrid_search_enabled if payload.hybrid is None else payload.hybrid
    rerank = settings.rerank_enabled if payload.rerank is None else payload.rerank

    try:
        hits, query_tokens = await vector_search_service.search_chunks(
            db,
            current_user,
            query=payload.query,
            top_k=payload.top_k,
            min_similarity=min_similarity,
            document_ids=payload.document_ids,
            mmr_lambda=payload.mmr_lambda,
            hybrid=hybrid,
            rerank=rerank,
        )
    except EmbeddingError as exc:
        raise AppError(str(exc), status_code=502, code="ai_error") from exc

    return SearchResponse(
        query=payload.query,
        results=[
            SearchResult(
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                file_name=hit.file_name,
                page_start=hit.page_start,
                page_end=hit.page_end,
                content=hit.content,
                token_count=hit.token_count,
                score=hit.score,
                vector_score=hit.vector_score,
                lexical_score=hit.lexical_score,
            )
            for hit in hits
        ],
        query_tokens=query_tokens,
        top_k=payload.top_k,
        min_similarity=min_similarity,
        hybrid=hybrid,
        reranked=rerank,
    )
