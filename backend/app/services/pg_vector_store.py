"""Vector store that keeps chunks in Postgres with the pgvector extension.

Used on hosts without a permanent disk, where a local Chroma directory would be lost.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import make_url

from app.core.config import settings
from app.schemas.document import TextChunk, VectorChunkMetadata, VectorSearchResult
from app.services.embeddings import (
    BaseEmbeddingService,
    SentenceTransformerEmbeddingService,
)
from app.services.vector_store import BaseVectorStore

logger = logging.getLogger(__name__)

FILTER_COLUMNS = {"user_id", "document_id", "filename", "page", "chunk_index"}
_COLUMNS = "id, text, user_id, document_id, filename, page, chunk_index, char_start, char_end"

_engine: Engine | None = None
_engine_lock = threading.Lock()


def _get_engine() -> Engine:
    """Return the shared synchronous engine, creating the table on first use."""
    global _engine
    with _engine_lock:
        if _engine is None:
            url = make_url(settings.DATABASE_URL.replace("postgres://", "postgresql://", 1))
            engine = create_engine(
                url.set(drivername="postgresql+psycopg2"),
                pool_size=5,
                pool_pre_ping=True,
                pool_recycle=300,
            )
            with engine.begin() as conn:
                # Two instances may start at once; only one may create the schema
                conn.execute(text("SELECT pg_advisory_xact_lock(724301)"))
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                conn.execute(
                    text(
                        """
                        CREATE TABLE IF NOT EXISTS document_chunks (
                            id TEXT PRIMARY KEY,
                            document_id VARCHAR(36) NOT NULL
                                REFERENCES documents(id) ON DELETE CASCADE,
                            user_id VARCHAR(36) NOT NULL,
                            filename TEXT NOT NULL,
                            page INTEGER NOT NULL,
                            chunk_index INTEGER NOT NULL,
                            char_start INTEGER,
                            char_end INTEGER,
                            text TEXT NOT NULL,
                            embedding vector NOT NULL
                        )
                        """
                    )
                )
                conn.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS ix_document_chunks_owner "
                        "ON document_chunks (user_id, document_id)"
                    )
                )
            _engine = engine
        return _engine


def _where(filters: dict[str, Any] | None) -> tuple[str, dict[str, Any]]:
    """Build a parameterised WHERE clause from metadata filters."""
    active = {k: v for k, v in (filters or {}).items() if v is not None}
    unknown = set(active) - FILTER_COLUMNS
    if unknown:
        # Ignoring a filter could return another user's text
        raise ValueError(f"Unsupported filters: {sorted(unknown)}")
    clause = " AND ".join(f"{key} = :{key}" for key in active)
    return (f"WHERE {clause}" if clause else ""), active


def _vector(values: list[float]) -> str:
    """Format an embedding as a pgvector literal."""
    return "[" + ",".join(repr(float(v)) for v in values) + "]"


def _to_result(row: Any, score: float) -> VectorSearchResult:
    return VectorSearchResult(
        chunk_id=row.id,
        text=row.text,
        metadata=VectorChunkMetadata(
            user_id=row.user_id,
            document_id=row.document_id,
            filename=row.filename,
            page=row.page,
            chunk_index=row.chunk_index,
            char_start=row.char_start,
            char_end=row.char_end,
        ),
        score=score,
    )


class PgVectorStore(BaseVectorStore):
    """Vector store backed by the application's own Postgres database."""

    def __init__(self, embedding_service: BaseEmbeddingService | None = None) -> None:
        self.embedding_service = (
            embedding_service or SentenceTransformerEmbeddingService()
        )
        self._engine = _get_engine()

    def add_chunks(
        self,
        chunks: list[TextChunk],
        document_id: str,
        user_id: str,
        embeddings: list[list[float]] | None = None,
    ) -> list[str]:
        """Index chunks and return their identifiers."""
        if not chunks:
            return []
        if not document_id or not user_id:
            raise ValueError("document_id and user_id must be non-empty strings.")
        # Postgres text cannot hold NUL characters, which some PDFs contain
        texts = [chunk.text.replace("\x00", "") for chunk in chunks]
        if embeddings is None:
            embeddings = self.embedding_service.embed_documents(texts)

        rows = []
        for idx, (chunk, body, vector) in enumerate(
            zip(chunks, texts, embeddings, strict=True)
        ):
            meta = VectorChunkMetadata.from_chunk(chunk, document_id, user_id)
            rows.append(
                {
                    **meta.model_dump(),
                    "id": f"{document_id}_{idx}",
                    "text": body,
                    "embedding": _vector(vector),
                }
            )
        with self._engine.begin() as conn:
            conn.execute(
                text("DELETE FROM document_chunks WHERE document_id = :document_id"),
                {"document_id": document_id},
            )
            conn.execute(
                text(
                    f"INSERT INTO document_chunks ({_COLUMNS}, embedding) VALUES "
                    "(:id, :text, :user_id, :document_id, :filename, :page, "
                    ":chunk_index, :char_start, :char_end, CAST(:embedding AS vector))"
                ),
                rows,
            )
        logger.info("Indexed %d chunks for document_id=%s", len(rows), document_id)
        return [row["id"] for row in rows]

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        filters: dict[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        """Return the k most similar chunks by cosine similarity."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return []
        where, params = _where(filters)
        params["query"] = _vector(self.embedding_service.embed_query(cleaned_query))
        params["k"] = k
        with self._engine.connect() as conn:
            rows = conn.execute(
                text(
                    f"SELECT {_COLUMNS}, embedding <=> CAST(:query AS vector) AS distance "
                    f"FROM document_chunks {where} ORDER BY distance LIMIT :k"
                ),
                params,
            ).all()
        return [_to_result(r, round(max(0.0, 1.0 - r.distance), 4)) for r in rows]

    def delete_by_document(self, document_id: str, user_id: str | None = None) -> int:
        """Delete a document's chunks and return how many were removed."""
        if not document_id:
            return 0
        where, params = _where({"document_id": document_id, "user_id": user_id})
        with self._engine.begin() as conn:
            return conn.execute(
                text(f"DELETE FROM document_chunks {where}"), params
            ).rowcount

    def get_chunks(
        self, filters: dict[str, Any] | None = None
    ) -> list[VectorSearchResult]:
        """Return every chunk matching the filters."""
        where, params = _where(filters)
        with self._engine.connect() as conn:
            rows = conn.execute(
                text(
                    f"SELECT {_COLUMNS} FROM document_chunks {where} "
                    "ORDER BY document_id, chunk_index"
                ),
                params,
            ).all()
        return [_to_result(r, 1.0) for r in rows]
