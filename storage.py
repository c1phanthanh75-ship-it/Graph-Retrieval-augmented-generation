"""
GRAG Storage — ChromaDB + Manifest
====================================
- Vectors lưu ở ChromaDB (semantic search)
- Metadata (tên file, page, region) lưu ở Manifest JSON
- Manifest cũng lưu tên file để có thể xét semantic field tại retrieval
"""
from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# Manifest — lưu metadata file
# ──────────────────────────────────────────────────────────────

class Manifest:
    """
    Lưu danh sách file đã index kèm metadata.
    Dùng để:
      1. Kiểm tra file đã được index chưa
      2. Xét tên file khi retrieval (semantic name matching)
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self._data: dict[str, dict] = {}
        self._load()

    def _load(self):
        if self.path.exists():
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    self._data = json.load(f)
            except Exception:
                self._data = {}

    def _save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2, ensure_ascii=False)

    def register(self, file_id: str, metadata: dict):
        self._data[file_id] = metadata
        self._save()

    def is_indexed(self, file_id: str) -> bool:
        return file_id in self._data

    def get(self, file_id: str) -> dict | None:
        return self._data.get(file_id)

    def all_files(self) -> list[dict]:
        return list(self._data.values())

    def file_names(self) -> list[str]:
        return [v.get("file_name", "") for v in self._data.values()]

    def delete(self, file_id: str):
        if file_id in self._data:
            del self._data[file_id]
            self._save()


# ──────────────────────────────────────────────────────────────
# ChromaDB wrapper
# ──────────────────────────────────────────────────────────────

class VectorStore:
    """
    Wrapper quanh ChromaDB.
    Metadata schema per document:
      - chunk_id:     str   (UUID)
      - file_id:      str   (hash của file gốc)
      - file_name:    str
      - page:         int
      - region_type:  str   (TEXT | FORMULA | TABLE)
      - chunk_index:  int   (vị trí chunk trong file)
      - text:         str   (text gốc của chunk)
      - latex:        str   (nếu FORMULA)
    """

    def __init__(self, persist_dir: Path, collection_name: str = "grag_documents"):
        self.persist_dir     = Path(persist_dir)
        self.collection_name = collection_name
        self._client         = None
        self._collection     = None

    def _get_collection(self):
        if self._collection is None:
            import chromadb  # type: ignore
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(f"ChromaDB collection '{self.collection_name}' sẵn sàng.")
        return self._collection

    # ── Add chunks ─────────────────────────────────────────────

    def add_chunks(
        self,
        chunks:    list[str],
        embeddings: list[np.ndarray],
        metadatas: list[dict],
    ) -> list[str]:
        """
        Thêm nhiều chunks vào collection.
        Trả về list chunk_id đã thêm.
        """
        col = self._get_collection()
        ids = [str(uuid.uuid4()) for _ in chunks]

        # Convert numpy arrays → list (ChromaDB requirement)
        emb_list = [e.tolist() for e in embeddings]

        # ChromaDB metadata chỉ chấp nhận str/int/float/bool
        safe_metas = [self._sanitize_meta(m) for m in metadatas]

        # Batch add (ChromaDB tự chia batch nếu quá lớn)
        col.add(
            ids=ids,
            embeddings=emb_list,
            documents=chunks,
            metadatas=safe_metas,
        )
        logger.debug(f"Thêm {len(chunks)} chunks vào ChromaDB")
        return ids

    # ── Query ──────────────────────────────────────────────────

    def query(
        self,
        query_embedding: np.ndarray,
        top_k: int = 8,
        where: dict | None = None,
    ) -> list[dict]:
        """
        Vector similarity search.
        Trả về list kết quả, mỗi phần tử:
          {id, text, metadata, distance}
        """
        col = self._get_collection()

        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding.tolist()],
            "n_results": min(top_k, max(1, col.count())),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        try:
            results = col.query(**kwargs)
        except Exception as e:
            logger.error(f"ChromaDB query lỗi: {e}")
            return []

        output = []
        for i, doc_id in enumerate(results["ids"][0]):
            output.append({
                "id":       doc_id,
                "text":     results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
                "score":    1.0 - results["distances"][0][i],  # cosine similarity
            })
        return output

    def query_multiple(
        self,
        query_embeddings: list[np.ndarray],
        top_k: int = 8,
        where: dict | None = None,
    ) -> list[list[dict]]:
        """Batch query nhiều embeddings."""
        return [self.query(emb, top_k, where) for emb in query_embeddings]

    # ── Delete ─────────────────────────────────────────────────

    def delete_by_file(self, file_id: str):
        """Xóa tất cả chunks của 1 file."""
        col = self._get_collection()
        try:
            col.delete(where={"file_id": {"$eq": file_id}})
            logger.info(f"Đã xóa chunks của file_id={file_id}")
        except Exception as e:
            logger.error(f"Xóa chunks lỗi: {e}")

    def count(self) -> int:
        return self._get_collection().count()

    # ── Stats ──────────────────────────────────────────────────

    def stats(self) -> dict:
        col = self._get_collection()
        total = col.count()
        return {
            "total_chunks": total,
            "collection":   self.collection_name,
            "persist_dir":  str(self.persist_dir),
        }

    # ── Helpers ────────────────────────────────────────────────

    @staticmethod
    def _sanitize_meta(meta: dict) -> dict:
        """Đảm bảo metadata chỉ chứa str/int/float/bool."""
        safe = {}
        for k, v in meta.items():
            if isinstance(v, (str, int, float, bool)):
                safe[k] = v
            elif isinstance(v, (list, dict)):
                safe[k] = json.dumps(v, ensure_ascii=False)
            else:
                safe[k] = str(v)
        return safe


# ──────────────────────────────────────────────────────────────
# DocumentStore — lưu document theo cơ chế DRAG
# ──────────────────────────────────────────────────────────────

class DocumentStore:
    """
    Lưu trữ documents theo kiến trúc DRAG:
      - Mỗi document được gán vào 1 partition (PartitionGraph)
      - Partition phân vùng theo tích vô hướng topic vectors của tên file
      - Retrieval dùng TARW thay vì brute-force scan toàn DB
      - ExpertiseCache tích lũy giúp TARW nhanh hơn theo thời gian

    Thay thế / bổ sung cho VectorStore thông thường.
    VectorStore vẫn được dùng để lưu actual vectors.
    DocumentStore quản lý partition metadata và TARW routing.
    """

    def __init__(self, storage_dir: Path):
        from grag.drag import PartitionGraph, ExpertiseCache
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        self.partition_graph = PartitionGraph(
            self.storage_dir / "partition_graph.json"
        )
        self.expertise_cache = ExpertiseCache(
            self.storage_dir / "expertise_cache.json"
        )

    def register_document(
        self,
        file_id:   str,
        file_name: str,
        topics:    list[str],
    ) -> str:
        """
        Đăng ký document vào partition graph.
        Trả về partition_id được gán.
        """
        return self.partition_graph.add_document(file_id, file_name, topics)

    def remove_document(self, file_id: str):
        self.partition_graph.remove_document(file_id)

    def make_tarw_retriever(self, vector_store: "VectorStore"):
        """Tạo TARWRetriever gắn với DocumentStore này."""
        from grag.drag import TARWRetriever
        return TARWRetriever(
            vector_store=vector_store,
            partition_graph=self.partition_graph,
            expertise_cache=self.expertise_cache,
        )

    def stats(self) -> dict:
        return {
            "partition_graph": self.partition_graph.stats(),
            "expertise_cache": self.expertise_cache.stats(),
        }
