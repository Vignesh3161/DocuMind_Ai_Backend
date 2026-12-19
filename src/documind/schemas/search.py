import uuid

from pydantic import BaseModel, Field

from documind.core.config import get_settings

settings = get_settings()


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2_000)
    top_k: int = Field(default=settings.retrieval_top_k, ge=1, le=50)
    min_similarity: float | None = Field(default=None, ge=0.0, le=1.0)
    document_ids: list[uuid.UUID] | None = Field(default=None, max_length=50)
    mmr_lambda: float | None = Field(default=None, ge=0.0, le=1.0)
    # Omit to use the server default; explicit values override it per request.
    hybrid: bool | None = None
    rerank: bool | None = None


class SearchResult(BaseModel):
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


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]
    query_tokens: int
    top_k: int
    min_similarity: float
    hybrid: bool
    reranked: bool
