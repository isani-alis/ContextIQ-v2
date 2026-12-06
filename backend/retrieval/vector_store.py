from __future__ import annotations

import pickle
from pathlib import Path
from typing import List, Tuple

import chromadb
import numpy as np
from chromadb.config import Settings as ChromaSettings
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from rank_bm25 import BM25Okapi

from backend.ingestion.parser import Chunk

EMBED_MODEL = "all-MiniLM-L6-v2"
DATA_DIR = Path(__file__).parent.parent.parent / "data"
CHROMADB_DIR = DATA_DIR / "chromadb"
BM25_PATH = DATA_DIR / "bm25.pkl"
COLLECTION_NAME = "document_chunks"
_HNSW_META = {"hnsw:space": "cosine"}


class VectorStore:
    """
    Hybrid retrieval: ChromaDB (persistent local vector DB) for dense search
    + BM25 for sparse search, combined via weighted score fusion.

    Supports incremental indexing — new files are added without full rebuild.
    """

    def __init__(self):
        CHROMADB_DIR.mkdir(parents=True, exist_ok=True)
        self._ef = SentenceTransformerEmbeddingFunction(
            model_name=EMBED_MODEL, device="cpu"
        )
        self._client = chromadb.PersistentClient(
            path=str(CHROMADB_DIR),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self._ef,
            metadata=_HNSW_META,
        )
        self.chunks: List[Chunk] = []
        self.bm25: BM25Okapi | None = None
        self._load_state()

    # ------------------------------------------------------------------
    # State bootstrap
    # ------------------------------------------------------------------

    def _load_state(self) -> None:
        """Reconstruct in-memory state from ChromaDB + persisted BM25."""
        if self._collection.count() == 0:
            return

        result = self._collection.get(include=["documents", "metadatas"])
        raw = sorted(
            zip(result["documents"], result["metadatas"]),
            key=lambda x: x[1]["chunk_id"],
        )
        self.chunks = [
            Chunk(
                text=doc,
                source=meta["source"],
                page=meta["page"],
                chunk_type=meta["chunk_type"],
                chunk_id=meta["chunk_id"],
            )
            for doc, meta in raw
        ]

        if BM25_PATH.exists():
            with open(BM25_PATH, "rb") as f:
                self.bm25 = pickle.load(f)
        else:
            self._rebuild_bm25()

    # ------------------------------------------------------------------
    # Build / Add
    # ------------------------------------------------------------------

    def build(self, chunks: List[Chunk]) -> None:
        """Full rebuild — clears existing index and replaces with new chunks."""
        try:
            self._client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self._ef,
            metadata=_HNSW_META,
        )

        for i, chunk in enumerate(chunks):
            chunk.chunk_id = i
        self.chunks = list(chunks)
        self._add_to_collection(chunks)
        self._rebuild_bm25()

    def add(self, new_chunks: List[Chunk]) -> None:
        """Incrementally add chunks without clearing existing data."""
        base_id = len(self.chunks)
        for i, chunk in enumerate(new_chunks):
            chunk.chunk_id = base_id + i
        self._add_to_collection(new_chunks)
        self.chunks.extend(new_chunks)
        self._rebuild_bm25()

    def _add_to_collection(self, chunks: List[Chunk], batch_size: int = 500) -> None:
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            self._collection.add(
                documents=[c.text for c in batch],
                metadatas=[
                    {
                        "source": c.source,
                        "page": c.page,
                        "chunk_type": c.chunk_type,
                        "chunk_id": c.chunk_id,
                    }
                    for c in batch
                ],
                ids=[str(c.chunk_id) for c in batch],
            )

    # ------------------------------------------------------------------
    # Retrieve
    # ------------------------------------------------------------------

    def dense_search(self, query: str, top_k: int = 10) -> List[Tuple[Chunk, float]]:
        n = min(top_k, self._collection.count())
        if n == 0:
            return []
        result = self._collection.query(
            query_texts=[query],
            n_results=n,
            include=["metadatas", "distances"],
        )
        output: List[Tuple[Chunk, float]] = []
        for meta, dist in zip(result["metadatas"][0], result["distances"][0]):
            cid = meta["chunk_id"]
            if 0 <= cid < len(self.chunks):
                # ChromaDB cosine distance = 1 - similarity; convert back
                output.append((self.chunks[cid], float(1.0 - dist)))
        return output

    def sparse_search(self, query: str, top_k: int = 10) -> List[Tuple[Chunk, float]]:
        if not self.bm25 or not self.chunks:
            return []
        tokens = query.lower().split()
        scores = self.bm25.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[i], float(scores[i])) for i in top_indices if scores[i] > 0]

    def hybrid_search(
        self,
        query: str,
        top_k: int = 10,
        dense_weight: float = 0.6,
        sparse_weight: float = 0.4,
    ) -> List[Tuple[Chunk, float]]:
        """Weighted score fusion of dense + sparse results."""
        fetch = top_k * 2
        dense = self.dense_search(query, fetch)
        sparse = self.sparse_search(query, fetch)

        # Normalise sparse scores to [0, 1]
        if sparse:
            max_s = max(s for _, s in sparse) or 1.0
            sparse = [(c, s / max_s) for c, s in sparse]

        fused: dict[int, float] = {}
        for chunk, score in dense:
            fused[chunk.chunk_id] = fused.get(chunk.chunk_id, 0.0) + dense_weight * score
        for chunk, score in sparse:
            fused[chunk.chunk_id] = fused.get(chunk.chunk_id, 0.0) + sparse_weight * score

        id_to_chunk = {c.chunk_id: c for c, _ in dense + sparse}
        ranked = sorted(fused, key=lambda x: fused[x], reverse=True)[:top_k]
        return [(id_to_chunk[cid], fused[cid]) for cid in ranked if cid in id_to_chunk]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def get_indexed_files(self) -> List[str]:
        return sorted({c.source for c in self.chunks})

    def clear(self) -> None:
        try:
            self._client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self._ef,
            metadata=_HNSW_META,
        )
        self.chunks = []
        self.bm25 = None
        if BM25_PATH.exists():
            BM25_PATH.unlink()

    def _rebuild_bm25(self) -> None:
        texts = [c.text for c in self.chunks]
        tokenised = [t.lower().split() for t in texts]
        self.bm25 = BM25Okapi(tokenised)
        BM25_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(BM25_PATH, "wb") as f:
            pickle.dump(self.bm25, f)

    # ------------------------------------------------------------------
    # Legacy compatibility (used by health check / eval)
    # ------------------------------------------------------------------

    @classmethod
    def exists(cls) -> bool:
        try:
            client = chromadb.PersistentClient(
                path=str(CHROMADB_DIR),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            col = client.get_collection(COLLECTION_NAME)
            return col.count() > 0
        except Exception:
            return False

    @classmethod
    def load(cls) -> "VectorStore":
        return cls()
