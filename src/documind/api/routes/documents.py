import uuid
from typing import Annotated

from fastapi import APIRouter, File, Query, Request, UploadFile, status

from documind.api.deps import CurrentUser, DbSession
from documind.core.config import get_settings
from documind.core.exceptions import AppError
from documind.core.rate_limit import limiter
from documind.db.models.document import DocumentStatus
from documind.schemas.documents import (
    DocumentListResponse,
    DocumentResponse,
    DownloadUrlResponse,
)
from documind.services import document_service, summary_service
from documind.services.llm_service import LLMError

router = APIRouter(prefix="/api/documents", tags=["documents"])
settings = get_settings()


@router.post(
    "",
    response_model=DocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload a PDF",
)
@limiter.limit("20/minute")
async def upload_document(
    request: Request,
    file: Annotated[UploadFile, File(description="PDF file (max 25 MB)")],
    current_user: CurrentUser,
    db: DbSession,
) -> DocumentResponse:
    document = await document_service.create_document(db, current_user, file)
    return DocumentResponse.model_validate(document)


@router.get("", response_model=DocumentListResponse, summary="List documents")
async def list_documents(
    current_user: CurrentUser,
    db: DbSession,
    page: Annotated[int, Query(ge=1)] = 1,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    status_filter: Annotated[
        DocumentStatus | None,
        Query(alias="status", description="Filter by processing status"),
    ] = None,
    q: Annotated[str | None, Query(max_length=200, description="Search file names")] = None,
) -> DocumentListResponse:
    items, total = await document_service.list_documents(
        db,
        current_user,
        page=page,
        limit=limit,
        status=status_filter,
        query=q,
    )
    pages = (total + limit - 1) // limit
    return DocumentListResponse(
        items=[DocumentResponse.model_validate(item) for item in items],
        total=total,
        page=page,
        limit=limit,
        pages=pages,
    )


@router.get("/{document_id}", response_model=DocumentResponse, summary="Document details")
async def get_document(
    document_id: uuid.UUID,
    current_user: CurrentUser,
    db: DbSession,
) -> DocumentResponse:
    document = await document_service.get_document(db, current_user, document_id)
    return DocumentResponse.model_validate(document)


@router.get(
    "/{document_id}/download",
    response_model=DownloadUrlResponse,
    summary="Presigned download URL",
)
async def get_download_url(
    document_id: uuid.UUID,
    current_user: CurrentUser,
    db: DbSession,
) -> DownloadUrlResponse:
    url, document = await document_service.create_download_url(db, current_user, document_id)
    return DownloadUrlResponse(
        url=url,
        file_name=document.file_name,
        expires_in=settings.download_url_expire_seconds,
    )


@router.post(
    "/{document_id}/reprocess",
    response_model=DocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Reprocess a document",
)
@limiter.limit("10/minute")
async def reprocess_document(
    request: Request,
    document_id: uuid.UUID,
    current_user: CurrentUser,
    db: DbSession,
) -> DocumentResponse:
    document = await document_service.reprocess_document(db, current_user, document_id)
    return DocumentResponse.model_validate(document)


@router.post(
    "/{document_id}/summary",
    response_model=DocumentResponse,
    summary="Summarize a document",
)
@limiter.limit("10/minute")
async def summarize_document(
    request: Request,
    document_id: uuid.UUID,
    current_user: CurrentUser,
    db: DbSession,
) -> DocumentResponse:
    try:
        document = await summary_service.summarize_document(db, current_user, document_id)
    except LLMError as exc:
        raise AppError(
            str(exc),
            status_code=502,
            code="ai_error",
            details={"document_id": str(document_id)},
        ) from exc
    return DocumentResponse.model_validate(document)


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document",
)
async def delete_document(
    document_id: uuid.UUID,
    current_user: CurrentUser,
    db: DbSession,
) -> None:
    await document_service.delete_document(db, current_user, document_id)
