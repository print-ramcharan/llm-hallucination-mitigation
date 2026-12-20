"""FastAPI REST routes for document ingestion and management with user & session isolation."""

from __future__ import annotations

import asyncio

from fastapi import (
    APIRouter,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from pydantic import BaseModel, Field

from src.indexing.manager import default_index_manager
from src.ingestion.models import Document, DocumentChunk, DocumentMetadata
from src.ingestion.registry import UnsupportedFormatError, default_registry
from src.ingestion.store import DocumentStore, default_store
from src.memory.session_registry import default_session_registry

router = APIRouter(prefix="/api/ingest", tags=["Ingestion"])


def _attach_session_scope(
    doc: Document, owner_id: str, session_id: str | None
) -> str | None:
    """Namespace document & chunks by owner_id and validate optional session scope."""
    DocumentStore.assign_owner(doc, owner_id)
    if session_id:
        session = default_session_registry.get_session(session_id)
        if not session or session.user_id != owner_id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session '{session_id}' not found for user '{owner_id}'.",
            )
        doc.metadata.extra["session_id"] = session_id
        for chunk in doc.chunks:
            chunk.metadata["session_id"] = session_id
        return session_id
    return None


def _register_doc_in_session(doc_id: str, session_id: str | None) -> None:
    """Attach a successfully indexed document ID to its target session."""
    if not session_id:
        return
    session = default_session_registry.get_session(session_id)
    if session and doc_id not in session.active_document_ids:
        default_session_registry.update_session(
            session_id=session_id,
            active_document_ids=[*session.active_document_ids, doc_id],
        )


class RawTextInput(BaseModel):
    """Schema for direct text/markdown ingestion."""

    title: str = Field(
        default="untitled.txt", description="Document title or pseudo-filename"
    )
    content: str = Field(..., description="Raw text or markdown content")
    format: str = Field(default="txt", description="Format: 'txt', 'md', or 'html'")
    document_type: str | None = Field(
        default=None,
        description="Optional explicit document type category (e.g. HR_POLICY, TECHNICAL_SPEC)",
    )
    session_id: str | None = Field(
        default=None,
        description="Optional session ID to isolate this document to a specific conversation.",
    )


class IngestResponse(BaseModel):
    """API response after successful ingestion."""

    success: bool = True
    document: Document
    message: str = "Document parsed and stored successfully"
    index_stats: dict | None = None


@router.post(
    "/upload", response_model=IngestResponse, status_code=status.HTTP_201_CREATED
)
async def upload_document(
    file: UploadFile = File(
        ..., description="Document file to parse (PDF, DOCX, TXT, MD, HTML)"
    ),
    document_type: str | None = Form(
        None, description="Optional explicit document type (e.g. HR_POLICY)"
    ),
    session_id: str | None = Form(
        None, description="Optional session ID to isolate document within a session"
    ),
    x_user_id: str = Header(default="default_user", alias="X-User-Id"),
) -> IngestResponse:
    """Upload and parse any supported document into the standardized Document format."""
    filename = file.filename or "uploaded_document"
    owner_id = x_user_id.strip() or "default_user"

    try:
        content_bytes = await file.read()
        if not content_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty.",
            )

        doc = await asyncio.to_thread(
            default_registry.parse_bytes,
            content=content_bytes,
            filename=filename,
            mime_type=file.content_type,
            file_size_bytes=len(content_bytes),
            document_type=document_type,
        )
        scoped_session_id = _attach_session_scope(
            doc, owner_id=owner_id, session_id=session_id
        )

        # Index chunks: Sentence-Transformers L2 embeddings -> FAISS + BM25 + Metadata Store
        idx_res = await asyncio.to_thread(
            default_index_manager.index_document,
            doc,
        )
        default_store.add(doc)
        _register_doc_in_session(doc.id, scoped_session_id)

        return IngestResponse(
            success=True,
            document=doc,
            message=f"Successfully parsed '{filename}' as {doc.metadata.file_type.value.upper()}",
            index_stats=idx_res,
        )
    except HTTPException:
        raise
    except UnsupportedFormatError as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to parse document '{filename}': {exc!s}",
        ) from exc


@router.post(
    "/text", response_model=IngestResponse, status_code=status.HTTP_201_CREATED
)
def ingest_text(
    payload: RawTextInput,
    x_user_id: str = Header(default="default_user", alias="X-User-Id"),
) -> IngestResponse:
    """Directly ingest raw text, Markdown, or HTML without a file upload."""
    if not payload.content.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Content cannot be empty.",
        )

    owner_id = x_user_id.strip() or "default_user"
    ext = payload.format.lower().lstrip(".")
    filename = payload.title
    if not filename.endswith(f".{ext}"):
        filename = f"{filename}.{ext}"

    content_bytes = payload.content.encode("utf-8")

    try:
        doc = default_registry.parse_bytes(
            content=content_bytes,
            filename=filename,
            file_size_bytes=len(content_bytes),
            document_type=payload.document_type,
        )
        scoped_session_id = _attach_session_scope(
            doc, owner_id=owner_id, session_id=payload.session_id
        )
        idx_res = default_index_manager.index_document(doc)
        default_store.add(doc)
        _register_doc_in_session(doc.id, scoped_session_id)

        return IngestResponse(
            success=True,
            document=doc,
            message=f"Successfully ingested raw text as {doc.metadata.file_type.value.upper()}",
            index_stats=idx_res,
        )
    except HTTPException:
        raise
    except UnsupportedFormatError as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to ingest text: {exc!s}",
        ) from exc


@router.get("/documents", response_model=list[DocumentMetadata])
def list_documents(
    session_id: str | None = Query(default=None),
    x_user_id: str = Header(default="default_user", alias="X-User-Id"),
) -> list[DocumentMetadata]:
    """Retrieve metadata for ingested documents scoped by user and optional session."""
    owner_id = x_user_id.strip() or "default_user"
    docs = default_store.list_all(owner_id=owner_id)
    if session_id:
        session = default_session_registry.get_session(session_id)
        if not session or session.user_id != owner_id:
            return []
        active_set = set(session.active_document_ids)
        docs = [
            d
            for d in docs
            if d.document_id in active_set or d.extra.get("session_id") == session_id
        ]
    return docs


@router.get("/documents/{doc_id}", response_model=Document)
def get_document(
    doc_id: str,
    x_user_id: str = Header(default="default_user", alias="X-User-Id"),
) -> Document:
    """Retrieve a specific document by its unique ID."""
    owner_id = x_user_id.strip() or "default_user"
    doc = default_store.get(doc_id, owner_id=owner_id)
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{doc_id}' not found.",
        )
    return doc


@router.get("/documents/{doc_id}/chunks", response_model=list[DocumentChunk])
def get_document_chunks(
    doc_id: str,
    x_user_id: str = Header(default="default_user", alias="X-User-Id"),
) -> list[DocumentChunk]:
    """Retrieve all semantic chunks and tagged metadata for a specific document."""
    owner_id = x_user_id.strip() or "default_user"
    doc = default_store.get(doc_id, owner_id=owner_id)
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{doc_id}' not found.",
        )
    return doc.chunks


@router.get("/indexes/stats")
def get_index_stats(
    x_user_id: str = Header(default="default_user", alias="X-User-Id"),
) -> dict:
    """Return indexed-document counts for the user workspace."""
    owner_id = x_user_id.strip() or "default_user"
    docs = default_store.list_all(owner_id=owner_id)
    return {"documents": len(docs), "chunks": sum(d.chunk_count for d in docs)}


@router.delete("/documents/{doc_id}")
def delete_document(
    doc_id: str,
    x_user_id: str = Header(default="default_user", alias="X-User-Id"),
) -> dict:
    """Delete a document by its unique ID and remove from all indexes."""
    owner_id = x_user_id.strip() or "default_user"
    deleted = default_store.delete(doc_id, owner_id=owner_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{doc_id}' not found.",
        )
    # Remove from FAISS, BM25, and Metadata Store (triggers cache invalidation)
    default_index_manager.remove_document(doc_id)
    for session in default_session_registry.list_sessions(user_id=owner_id):
        if doc_id in session.active_document_ids:
            default_session_registry.update_session(
                session_id=session.session_id,
                active_document_ids=[d for d in session.active_document_ids if d != doc_id],
            )
    return {
        "success": True,
        "message": f"Document '{doc_id}' deleted and unindexed successfully.",
    }
