"""External Conversation Vector Store (FAISS) & PostgreSQL/SQLite Persistence Engine."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sqlalchemy import (
    Column,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    event,
    select,
    update,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import Engine

from src.indexing.embeddings import EmbeddingEngine, default_embedding_engine
from src.memory.models import (
    EpisodicMemoryItem,
    HierarchicalSummary,
    MemoryPermissions,
    Session,
)


def _normalize_database_url(raw_url: str) -> str:
    """Normalize PostgreSQL URLs to use the psycopg v3 SQLAlchemy dialect."""
    url = raw_url.strip()
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://") :]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://") :]
    return url


class ExternalMemoryStore:
    """Hybrid PostgreSQL/SQLite + FAISS Vector Index store for external episodic memory.

    Stores structured session metadata, fine-grained permissions, conversation turns, and
    hierarchical summaries in PostgreSQL (via ``DATABASE_URL``) with automatic local SQLite
    fallback, while indexing semantic embeddings in a persisted FAISS ``IndexFlatIP`` index
    for cosine-similarity retrieval.
    """

    def __init__(
        self,
        db_path: Path | str | None = None,
        storage_dir: Path | str | None = None,
        embedding_engine: EmbeddingEngine | None = None,
        database_url: str | None = None,
    ) -> None:
        self.storage_dir = Path(storage_dir) if storage_dir else Path("data/memory")
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = Path(db_path) if db_path else self.storage_dir / "memory.db"
        self.embedding_engine = embedding_engine or default_embedding_engine

        env_db_url = os.getenv("DATABASE_URL", "").strip()
        if database_url:
            resolved_url = _normalize_database_url(database_url)
        elif db_path is not None or storage_dir is not None:
            # Explicit path/dir isolates test stores from global DATABASE_URL.
            resolved_url = f"sqlite:///{self.db_path.as_posix()}"
        elif env_db_url:
            resolved_url = _normalize_database_url(env_db_url)
        else:
            resolved_url = f"sqlite:///{self.db_path.as_posix()}"

        self.database_url = resolved_url
        self.is_postgres = self.database_url.startswith("postgresql")

        engine_kwargs: dict[str, Any] = {"future": True, "pool_pre_ping": True}
        if self.database_url.startswith("sqlite"):
            engine_kwargs["connect_args"] = {"check_same_thread": False, "timeout": 10.0}

        self.engine: Engine = create_engine(self.database_url, **engine_kwargs)
        if self.database_url.startswith("sqlite"):
            @event.listens_for(self.engine, "connect")
            def _set_sqlite_pragma(dbapi_connection, _connection_record):
                cursor = dbapi_connection.cursor()
                cursor.execute("PRAGMA journal_mode=WAL")
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.close()

        self._metadata = MetaData()
        self._sessions_tbl = Table(
            "sessions",
            self._metadata,
            Column("session_id", String(128), primary_key=True),
            Column("user_id", String(128), nullable=False, index=True),
            Column("title", String(512), nullable=False),
            Column("created_at", String(64), nullable=False),
            Column("updated_at", String(64), nullable=False),
            Column("active_document_ids_json", Text, nullable=False),
            Column("turn_count", Integer, nullable=False, default=0),
            Column("is_active", Integer, nullable=False, default=1),
            Column("summary", Text, nullable=True),
            Column("metadata_json", Text, nullable=False),
        )
        self._permissions_tbl = Table(
            "permissions",
            self._metadata,
            Column("entity_id", String(128), primary_key=True),
            Column("read_enabled", Integer, nullable=False, default=1),
            Column("write_enabled", Integer, nullable=False, default=1),
            Column("auto_summarize", Integer, nullable=False, default=1),
            Column("max_injected_memories", Integer, nullable=False, default=3),
            Column("max_injected_tokens", Integer, nullable=False, default=250),
        )
        self._memories_tbl = Table(
            "episodic_memories",
            self._metadata,
            Column("memory_id", String(128), primary_key=True),
            Column(
                "session_id",
                String(128),
                ForeignKey("sessions.session_id", ondelete="CASCADE"),
                nullable=False,
            ),
            Column("user_id", String(128), nullable=False),
            Column("turn_index", Integer, nullable=False),
            Column("query", Text, nullable=False),
            Column("intent", String(64), nullable=True),
            Column("answer", Text, nullable=False),
            Column("verified_facts_json", Text, nullable=False),
            Column("referenced_doc_ids_json", Text, nullable=False),
            Column("citations_json", Text, nullable=False),
            Column("timestamp", String(64), nullable=False),
            Column("importance_score", Float, nullable=False, default=1.0),
            Column("tags_json", Text, nullable=False),
            Column("metadata_json", Text, nullable=False),
            Index("idx_memories_session", "session_id"),
            Index("idx_memories_user", "user_id"),
        )
        self._summaries_tbl = Table(
            "hierarchical_summaries",
            self._metadata,
            Column("summary_id", String(128), primary_key=True),
            Column(
                "session_id",
                String(128),
                ForeignKey("sessions.session_id", ondelete="CASCADE"),
                nullable=False,
            ),
            Column("level", Integer, nullable=False, default=1),
            Column("title", String(512), nullable=False),
            Column("summary_text", Text, nullable=False),
            Column("key_entities_json", Text, nullable=False),
            Column("turn_count", Integer, nullable=False, default=0),
            Column("created_at", String(64), nullable=False),
            Index("idx_summaries_session", "session_id"),
        )

        # FAISS vector persistence paths
        self.faiss_index_path = self.storage_dir / "memory.faiss"
        self.vector_index_path = self.storage_dir / "memory_vector.npy"
        self.vector_map_path = self.storage_dir / "memory_vector_map.json"

        self._lock = threading.RLock()
        self._memory_vectors: dict[str, np.ndarray] = {}
        self._summary_vectors: dict[str, np.ndarray] = {}
        self._memory_faiss: faiss.Index | None = None
        self._memory_faiss_ids: list[str] = []

        self._init_db()
        self._load_vector_cache()

    def _init_db(self) -> None:
        """Create schema tables if they do not exist."""
        self._metadata.create_all(self.engine)

    def _upsert(
        self,
        conn,
        table: Table,
        values: dict[str, Any],
        conflict_col: str,
        update_cols: list[str],
    ) -> None:
        if self.is_postgres:
            stmt = pg_insert(table).values(**values)
            stmt = stmt.on_conflict_do_update(
                index_elements=[conflict_col],
                set_={col: getattr(stmt.excluded, col) for col in update_cols},
            )
            conn.execute(stmt)
        else:
            stmt = sqlite_insert(table).values(**values)
            stmt = stmt.on_conflict_do_update(
                index_elements=[conflict_col],
                set_={col: getattr(stmt.excluded, col) for col in update_cols},
            )
            conn.execute(stmt)

    def _rebuild_faiss_locked(self) -> None:
        """Rebuild in-memory FAISS IndexFlatIP from cached memory vectors."""
        if not self._memory_vectors:
            self._memory_faiss = None
            self._memory_faiss_ids = []
            return
        ids = list(self._memory_vectors.keys())
        vecs = np.vstack([self._memory_vectors[mid] for mid in ids]).astype(np.float32)
        dim = int(vecs.shape[1])
        index = faiss.IndexFlatIP(dim)
        index.add(vecs)
        self._memory_faiss = index
        self._memory_faiss_ids = ids

    def _load_vector_cache(self) -> None:
        """Load persisted FAISS / numpy vector embeddings from disk if available."""
        with self._lock:
            if self.vector_index_path.exists() and self.vector_map_path.exists():
                try:
                    vectors = np.load(str(self.vector_index_path))
                    with open(self.vector_map_path, encoding="utf-8") as f:
                        meta = json.load(f)
                    memory_ids = meta.get("memory_ids", [])
                    summary_ids = meta.get("summary_ids", [])

                    split_point = len(memory_ids)
                    if len(vectors) == split_point + len(summary_ids):
                        for idx, mid in enumerate(memory_ids):
                            self._memory_vectors[mid] = vectors[idx]
                        for idx, sid in enumerate(summary_ids):
                            self._summary_vectors[sid] = vectors[split_point + idx]
                except Exception:
                    self._memory_vectors.clear()
                    self._summary_vectors.clear()

            if self.faiss_index_path.exists() and self.vector_map_path.exists() and not self._memory_vectors:
                try:
                    idx = faiss.read_index(str(self.faiss_index_path))
                    with open(self.vector_map_path, encoding="utf-8") as f:
                        meta = json.load(f)
                    memory_ids = meta.get("memory_ids", [])
                    if idx.ntotal == len(memory_ids):
                        for pos, mid in enumerate(memory_ids):
                            self._memory_vectors[mid] = idx.reconstruct(pos)
                except Exception:
                    pass

            self._rebuild_faiss_locked()

    def _save_vector_cache(self) -> None:
        """Save FAISS index, numpy vector cache, and ID mapping to disk."""
        with self._lock:
            self._rebuild_faiss_locked()
            try:
                mem_items = list(self._memory_vectors.items())
                sum_items = list(self._summary_vectors.items())

                if self._memory_faiss is not None:
                    faiss.write_index(self._memory_faiss, str(self.faiss_index_path))
                elif self.faiss_index_path.exists():
                    self.faiss_index_path.unlink()

                all_vecs = [v for _, v in mem_items] + [v for _, v in sum_items]
                if all_vecs:
                    stacked = np.vstack(all_vecs).astype(np.float32)
                    np.save(str(self.vector_index_path), stacked)
                elif self.vector_index_path.exists():
                    self.vector_index_path.unlink()

                meta = {
                    "memory_ids": [k for k, _ in mem_items],
                    "summary_ids": [k for k, _ in sum_items],
                }
                with open(self.vector_map_path, "w", encoding="utf-8") as f:
                    json.dump(meta, f, indent=2)
            except Exception:
                pass

    # =========================================================================
    # Session Operations
    # =========================================================================

    def save_session(self, session: Session) -> Session:
        """Upsert a session record."""
        values = {
            "session_id": session.session_id,
            "user_id": session.user_id,
            "title": session.title,
            "created_at": session.created_at,
            "updated_at": session.updated_at,
            "active_document_ids_json": json.dumps(session.active_document_ids),
            "turn_count": session.turn_count,
            "is_active": 1 if session.is_active else 0,
            "summary": session.summary,
            "metadata_json": json.dumps(session.metadata),
        }
        with self.engine.begin() as conn:
            self._upsert(
                conn,
                self._sessions_tbl,
                values,
                "session_id",
                [
                    "user_id",
                    "title",
                    "updated_at",
                    "active_document_ids_json",
                    "turn_count",
                    "is_active",
                    "summary",
                    "metadata_json",
                ],
            )
        return session

    def get_session(self, session_id: str) -> Session | None:
        """Retrieve a session by its ID."""
        with self.engine.connect() as conn:
            row = conn.execute(
                select(self._sessions_tbl).where(
                    self._sessions_tbl.c.session_id == session_id
                )
            ).mappings().first()
            if not row:
                return None
            return self._row_to_session(row)

    def list_sessions(
        self, user_id: str | None = None, is_active: bool | None = None
    ) -> list[Session]:
        """List sessions optionally filtered by user ID and active status."""
        stmt = select(self._sessions_tbl)
        if user_id:
            stmt = stmt.where(self._sessions_tbl.c.user_id == user_id)
        if is_active is not None:
            stmt = stmt.where(
                self._sessions_tbl.c.is_active == (1 if is_active else 0)
            )
        stmt = stmt.order_by(self._sessions_tbl.c.updated_at.desc())
        with self.engine.connect() as conn:
            rows = conn.execute(stmt).mappings().all()
            return [self._row_to_session(row) for row in rows]

    def delete_session(self, session_id: str) -> bool:
        """Delete a session, its permissions, episodic turns, and summaries."""
        mems = self.list_session_memories(session_id)
        sums = self.list_session_summaries(session_id)
        with self.engine.begin() as conn:
            conn.execute(
                delete(self._permissions_tbl).where(
                    self._permissions_tbl.c.entity_id == session_id
                )
            )
            conn.execute(
                delete(self._summaries_tbl).where(
                    self._summaries_tbl.c.session_id == session_id
                )
            )
            conn.execute(
                delete(self._memories_tbl).where(
                    self._memories_tbl.c.session_id == session_id
                )
            )
            res = conn.execute(
                delete(self._sessions_tbl).where(
                    self._sessions_tbl.c.session_id == session_id
                )
            )
            deleted = res.rowcount > 0

        if deleted:
            with self._lock:
                for m in mems:
                    self._memory_vectors.pop(m.memory_id, None)
                for s in sums:
                    self._summary_vectors.pop(s.summary_id, None)
            self._save_vector_cache()
        return deleted

    @staticmethod
    def _row_to_session(row: Any) -> Session:
        return Session(
            session_id=row["session_id"],
            user_id=row["user_id"],
            title=row["title"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            active_document_ids=json.loads(row["active_document_ids_json"]),
            turn_count=row["turn_count"],
            is_active=bool(row["is_active"]),
            summary=row["summary"],
            metadata=json.loads(row["metadata_json"]),
        )

    # =========================================================================
    # Permissions Operations
    # =========================================================================

    def get_permissions(self, entity_id: str = "global") -> MemoryPermissions:
        """Get read/write permissions for a session or global default."""
        with self.engine.connect() as conn:
            row = conn.execute(
                select(self._permissions_tbl).where(
                    self._permissions_tbl.c.entity_id == entity_id
                )
            ).mappings().first()
            if not row:
                return MemoryPermissions()
            return MemoryPermissions(
                read_enabled=bool(row["read_enabled"]),
                write_enabled=bool(row["write_enabled"]),
                auto_summarize=bool(row["auto_summarize"]),
                max_injected_memories=row["max_injected_memories"],
                max_injected_tokens=row["max_injected_tokens"],
            )

    def save_permissions(
        self, entity_id: str, permissions: MemoryPermissions
    ) -> MemoryPermissions:
        """Persist read/write permissions for a session or global default."""
        values = {
            "entity_id": entity_id,
            "read_enabled": 1 if permissions.read_enabled else 0,
            "write_enabled": 1 if permissions.write_enabled else 0,
            "auto_summarize": 1 if permissions.auto_summarize else 0,
            "max_injected_memories": permissions.max_injected_memories,
            "max_injected_tokens": permissions.max_injected_tokens,
        }
        with self.engine.begin() as conn:
            self._upsert(
                conn,
                self._permissions_tbl,
                values,
                "entity_id",
                [
                    "read_enabled",
                    "write_enabled",
                    "auto_summarize",
                    "max_injected_memories",
                    "max_injected_tokens",
                ],
            )
        return permissions

    # =========================================================================
    # Episodic Memory Operations
    # =========================================================================

    def _build_memory_embedding_text(self, item: EpisodicMemoryItem) -> str:
        """Construct semantic text passage to represent memory item in vector space."""
        parts = [f"Query: {item.query}"]
        if item.intent:
            parts.append(f"Intent: {item.intent}")
        if item.verified_facts:
            facts = " ".join(item.verified_facts[:5])
            parts.append(f"Verified Facts: {facts}")
        parts.append(f"Answer: {item.answer[:300]}")
        return " | ".join(parts)

    def save_memory_item(self, item: EpisodicMemoryItem) -> EpisodicMemoryItem:
        """Store an episodic memory turn in the relational DB and index its vector in FAISS."""
        values = {
            "memory_id": item.memory_id,
            "session_id": item.session_id,
            "user_id": item.user_id,
            "turn_index": item.turn_index,
            "query": item.query,
            "intent": item.intent,
            "answer": item.answer,
            "verified_facts_json": json.dumps(item.verified_facts),
            "referenced_doc_ids_json": json.dumps(item.referenced_doc_ids),
            "citations_json": json.dumps(item.citations),
            "timestamp": item.timestamp,
            "importance_score": item.importance_score,
            "tags_json": json.dumps(item.tags),
            "metadata_json": json.dumps(item.metadata),
        }
        with self.engine.begin() as conn:
            exists = (
                conn.execute(
                    select(self._memories_tbl.c.memory_id).where(
                        self._memories_tbl.c.memory_id == item.memory_id
                    )
                ).first()
                is not None
            )
            self._upsert(
                conn,
                self._memories_tbl,
                values,
                "memory_id",
                [
                    "query",
                    "intent",
                    "answer",
                    "verified_facts_json",
                    "referenced_doc_ids_json",
                    "citations_json",
                    "importance_score",
                    "tags_json",
                    "metadata_json",
                ],
            )
            if not exists:
                conn.execute(
                    update(self._sessions_tbl)
                    .where(self._sessions_tbl.c.session_id == item.session_id)
                    .values(
                        turn_count=self._sessions_tbl.c.turn_count + 1,
                        updated_at=item.timestamp,
                    )
                )

        text_to_embed = self._build_memory_embedding_text(item)
        try:
            vec = self.embedding_engine.embed_query(text_to_embed)
            with self._lock:
                self._memory_vectors[item.memory_id] = vec
            self._save_vector_cache()
        except Exception:
            pass

        return item

    def get_memory_item(self, memory_id: str) -> EpisodicMemoryItem | None:
        """Retrieve an episodic memory item by ID."""
        with self.engine.connect() as conn:
            row = conn.execute(
                select(self._memories_tbl).where(
                    self._memories_tbl.c.memory_id == memory_id
                )
            ).mappings().first()
            if not row:
                return None
            return self._row_to_memory_item(row)

    def list_session_memories(self, session_id: str) -> list[EpisodicMemoryItem]:
        """List all episodic memories for a given session sorted chronologically."""
        with self.engine.connect() as conn:
            rows = (
                conn.execute(
                    select(self._memories_tbl)
                    .where(self._memories_tbl.c.session_id == session_id)
                    .order_by(self._memories_tbl.c.turn_index.asc())
                )
                .mappings()
                .all()
            )
            return [self._row_to_memory_item(row) for row in rows]

    def delete_memory_item(self, memory_id: str) -> bool:
        """Delete an individual memory item and remove it from FAISS vector index."""
        with self.engine.begin() as conn:
            row = (
                conn.execute(
                    select(self._memories_tbl.c.session_id).where(
                        self._memories_tbl.c.memory_id == memory_id
                    )
                )
                .mappings()
                .first()
            )
            res = conn.execute(
                delete(self._memories_tbl).where(
                    self._memories_tbl.c.memory_id == memory_id
                )
            )
            deleted = res.rowcount > 0
            if deleted and row:
                sess = (
                    conn.execute(
                        select(self._sessions_tbl.c.turn_count).where(
                            self._sessions_tbl.c.session_id == row["session_id"]
                        )
                    )
                    .mappings()
                    .first()
                )
                if sess:
                    new_count = max(0, int(sess["turn_count"]) - 1)
                    conn.execute(
                        update(self._sessions_tbl)
                        .where(self._sessions_tbl.c.session_id == row["session_id"])
                        .values(turn_count=new_count)
                    )
        if deleted:
            with self._lock:
                self._memory_vectors.pop(memory_id, None)
            self._save_vector_cache()
        return deleted

    def clear_session_memories(self, session_id: str) -> int:
        """Clear all episodic memories and summaries for a specific session."""
        mems = self.list_session_memories(session_id)
        sums = self.list_session_summaries(session_id)
        with self.engine.begin() as conn:
            conn.execute(
                delete(self._summaries_tbl).where(
                    self._summaries_tbl.c.session_id == session_id
                )
            )
            res = conn.execute(
                delete(self._memories_tbl).where(
                    self._memories_tbl.c.session_id == session_id
                )
            )
            conn.execute(
                update(self._sessions_tbl)
                .where(self._sessions_tbl.c.session_id == session_id)
                .values(turn_count=0, summary=None)
            )
            cleared = res.rowcount

        with self._lock:
            for m in mems:
                self._memory_vectors.pop(m.memory_id, None)
            for s in sums:
                self._summary_vectors.pop(s.summary_id, None)
        self._save_vector_cache()
        return cleared

    @staticmethod
    def _row_to_memory_item(row: Any) -> EpisodicMemoryItem:
        return EpisodicMemoryItem(
            memory_id=row["memory_id"],
            session_id=row["session_id"],
            user_id=row["user_id"],
            turn_index=row["turn_index"],
            query=row["query"],
            intent=row["intent"],
            answer=row["answer"],
            verified_facts=json.loads(row["verified_facts_json"]),
            referenced_doc_ids=json.loads(row["referenced_doc_ids_json"]),
            citations=json.loads(row["citations_json"]),
            timestamp=row["timestamp"],
            importance_score=row["importance_score"],
            tags=json.loads(row["tags_json"]),
            metadata=json.loads(row["metadata_json"]),
        )

    # =========================================================================
    # Hierarchical Summary Operations
    # =========================================================================

    def save_summary(self, summary: HierarchicalSummary) -> HierarchicalSummary:
        """Persist hierarchical summary in DB and index its dense vector."""
        values = {
            "summary_id": summary.summary_id,
            "session_id": summary.session_id,
            "level": summary.level,
            "title": summary.title,
            "summary_text": summary.summary_text,
            "key_entities_json": json.dumps(summary.key_entities),
            "turn_count": summary.turn_count,
            "created_at": summary.created_at,
        }
        with self.engine.begin() as conn:
            self._upsert(
                conn,
                self._summaries_tbl,
                values,
                "summary_id",
                ["title", "summary_text", "key_entities_json", "turn_count"],
            )
            conn.execute(
                update(self._sessions_tbl)
                .where(self._sessions_tbl.c.session_id == summary.session_id)
                .values(summary=summary.summary_text, updated_at=summary.created_at)
            )

        try:
            vec = self.embedding_engine.embed_query(
                f"Summary: {summary.title} | {summary.summary_text}"
            )
            with self._lock:
                self._summary_vectors[summary.summary_id] = vec
            self._save_vector_cache()
        except Exception:
            pass

        return summary

    def list_session_summaries(self, session_id: str) -> list[HierarchicalSummary]:
        """Retrieve all hierarchical summaries for a session."""
        with self.engine.connect() as conn:
            rows = (
                conn.execute(
                    select(self._summaries_tbl)
                    .where(self._summaries_tbl.c.session_id == session_id)
                    .order_by(self._summaries_tbl.c.created_at.desc())
                )
                .mappings()
                .all()
            )
            return [
                HierarchicalSummary(
                    summary_id=row["summary_id"],
                    session_id=row["session_id"],
                    level=row["level"],
                    title=row["title"],
                    summary_text=row["summary_text"],
                    key_entities=json.loads(row["key_entities_json"]),
                    turn_count=row["turn_count"],
                    created_at=row["created_at"],
                )
                for row in rows
            ]

    # =========================================================================
    # Semantic Search Operations (FAISS Inner Product / Cosine Similarity)
    # =========================================================================

    def search_memories(
        self,
        query: str,
        session_id: str | None = None,
        user_id: str | None = None,
        top_k: int = 3,
        min_similarity: float = 0.25,
        use_cache: bool = True,
    ) -> tuple[list[EpisodicMemoryItem], list[float]]:
        """Perform FAISS semantic vector similarity search over past episodic memories."""
        if not query.strip():
            return [], []

        stmt = select(self._memories_tbl)
        if session_id:
            stmt = stmt.where(self._memories_tbl.c.session_id == session_id)
        if user_id:
            stmt = stmt.where(self._memories_tbl.c.user_id == user_id)

        with self.engine.connect() as conn:
            rows = conn.execute(stmt).mappings().all()
            all_candidates = [self._row_to_memory_item(row) for row in rows]

        if not all_candidates:
            return [], []

        candidates_by_id = {c.memory_id: c for c in all_candidates}
        scored_candidates: list[tuple[EpisodicMemoryItem, float]] = []
        try:
            query_vec = self.embedding_engine.embed_query(query, use_cache=use_cache)
            faiss_scores: dict[str, float] = {}
            with self._lock:
                if self._memory_faiss is not None and self._memory_faiss.ntotal > 0:
                    q_mat = np.expand_dims(
                        np.asarray(query_vec, dtype=np.float32), axis=0
                    )
                    k = min(self._memory_faiss.ntotal, max(top_k * 10, len(all_candidates)))
                    dists, idxs = self._memory_faiss.search(q_mat, k)
                    for dist, idx in zip(dists[0], idxs[0], strict=True):
                        if 0 <= idx < len(self._memory_faiss_ids):
                            mid = self._memory_faiss_ids[idx]
                            if mid in candidates_by_id:
                                faiss_scores[mid] = float(dist)

            with self._lock:
                mem_vecs_snapshot = dict(self._memory_vectors)

            for item in all_candidates:
                if item.memory_id in faiss_scores:
                    sim = faiss_scores[item.memory_id]
                elif item.memory_id in mem_vecs_snapshot:
                    sim = float(np.dot(query_vec, mem_vecs_snapshot[item.memory_id]))
                else:
                    sim = self._compute_token_overlap(
                        query, item.query + " " + item.answer
                    )
                effective_score = sim * item.importance_score
                if effective_score >= min_similarity:
                    scored_candidates.append((item, effective_score))
        except Exception:
            for item in all_candidates:
                sim = self._compute_token_overlap(query, item.query + " " + item.answer)
                if sim >= min_similarity:
                    scored_candidates.append((item, sim))

        scored_candidates.sort(key=lambda x: x[1], reverse=True)
        top_matches = scored_candidates[:top_k]
        return [item for item, _ in top_matches], [score for _, score in top_matches]

    def search_summaries(
        self,
        query: str,
        session_id: str | None = None,
        user_id: str | None = None,
        top_k: int = 2,
        min_similarity: float = 0.25,
        use_cache: bool = True,
    ) -> tuple[list[HierarchicalSummary], list[float]]:
        """Search persistent summaries matching query semantics."""
        stmt = select(self._summaries_tbl).join(
            self._sessions_tbl,
            self._sessions_tbl.c.session_id == self._summaries_tbl.c.session_id,
        )
        if session_id:
            stmt = stmt.where(self._summaries_tbl.c.session_id == session_id)
        if user_id:
            stmt = stmt.where(self._sessions_tbl.c.user_id == user_id)

        with self.engine.connect() as conn:
            rows = conn.execute(stmt).mappings().all()
            all_summaries = [
                HierarchicalSummary(
                    summary_id=row["summary_id"],
                    session_id=row["session_id"],
                    level=row["level"],
                    title=row["title"],
                    summary_text=row["summary_text"],
                    key_entities=json.loads(row["key_entities_json"]),
                    turn_count=row["turn_count"],
                    created_at=row["created_at"],
                )
                for row in rows
            ]

        if not all_summaries:
            return [], []

        scored: list[tuple[HierarchicalSummary, float]] = []
        try:
            query_vec = self.embedding_engine.embed_query(query, use_cache=use_cache)
            with self._lock:
                sum_vecs_snapshot = dict(self._summary_vectors)
            for s in all_summaries:
                if s.summary_id in sum_vecs_snapshot:
                    vec = sum_vecs_snapshot[s.summary_id]
                    sim = float(np.dot(query_vec, vec))
                else:
                    sim = self._compute_token_overlap(
                        query, s.title + " " + s.summary_text
                    )
                if sim >= min_similarity:
                    scored.append((s, sim))
        except Exception:
            for s in all_summaries:
                sim = self._compute_token_overlap(query, s.title + " " + s.summary_text)
                if sim >= min_similarity:
                    scored.append((s, sim))

        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[:top_k]
        return [s for s, _ in top], [sc for _, sc in top]

    @staticmethod
    def _compute_token_overlap(str1: str, str2: str) -> float:
        """Token-level Jaccard similarity fallback."""
        set1 = set(str1.lower().split())
        set2 = set(str2.lower().split())
        if not set1 or not set2:
            return 0.0
        intersection = len(set1.intersection(set2))
        union = len(set1.union(set2))
        return float(intersection) / float(union) if union > 0 else 0.0

    def clear_all(self) -> None:
        """Wipe all session and memory data (useful for test isolation)."""
        with self._lock:
            self._memory_vectors.clear()
            self._summary_vectors.clear()
            self._memory_faiss = None
            self._memory_faiss_ids = []
        if self.faiss_index_path.exists():
            self.faiss_index_path.unlink()
        if self.vector_index_path.exists():
            self.vector_index_path.unlink()
        if self.vector_map_path.exists():
            self.vector_map_path.unlink()
        with self.engine.begin() as conn:
            conn.execute(delete(self._permissions_tbl))
            conn.execute(delete(self._summaries_tbl))
            conn.execute(delete(self._memories_tbl))
            conn.execute(delete(self._sessions_tbl))


default_memory_store = ExternalMemoryStore()
