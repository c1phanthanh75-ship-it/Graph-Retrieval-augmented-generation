r"""
GRAG — DRAG Document Partitioning + TARW Retrieval
====================================================
Dựa trên: "Distributed Retrieval-Augmented Generation" (arXiv:2505.00443)

Adaptation cho single-node GRAG (không có P2P network):
  - "Peer"     → Partition (nhóm documents liên quan)
  - "Network"  → PartitionGraph (đồ thị liên kết giữa partitions)
  - "TARW"     → traverse PartitionGraph theo topic similarity
                 thay vì random walk qua mạng P2P

Cơ chế lưu document theo bài báo:
  1. Mỗi document được gán topics (dùng Gemma4 hoặc TF-IDF)
  2. Documents được phân vùng bằng tích vô hướng của topic vectors tên file
     → documents có tên/topic gần nhau → cùng partition
  3. PartitionGraph lưu adjacency dựa trên độ tương đồng topic giữa partitions
  4. Expertise cache E = {partition_id → [topics]} cho phép TARW
     ưu tiên partition có chuyên môn phù hợp với query

TARW flow (Algorithm 1 từ bài báo, adapted):
  query
    │
    ▼ ExtractTopic(q)  → T (topic vector)
    │
    ▼ init Queue = [(partition_0, hop=0)], Visited, ExpertiseCache E
    │
    ┌─ dequeue (p_i, h) ────────────────────────────────────────────┐
    │  if h >= H_max → skip                                         │
    │  result = QueryLocal(p_i, q)    ← ChromaDB query trong partition│
    │  if Relevance(result, q) >= θ:                                │
    │      E ← E ∪ {(p_i, T)}                                      │
    │      return PrivacyFilter(result)  ← trả về kết quả           │
    │  else:                                                         │
    │      N_i = Neighbors(p_i) \ Visited                           │
    │      S   = RelevanceScore(N_i, E, T)  ← dot product topics    │
    │      top_k = SelectTopK(N_i, S, k)                            │
    │      Enqueue(top_k, h+1)                                      │
    └────────────────────────────────────────────────────────────────┘
"""
from __future__ import annotations

import json
import logging
import math
import re
import uuid
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────

PARTITION_SIMILARITY_THRESHOLD = 0.35  # ngưỡng tích vô hướng để nối edge
TARW_H_MAX    = 6    # max hops (Algorithm 1, line 7)
TARW_K        = 4    # neighbor selection count per hop (Algorithm 1, line 17)
TARW_THETA    = 0.45 # relevance threshold (Algorithm 1, line 11)
TOPIC_DIM     = 256  # dimension của topic vector (hashing trick)
MAX_PARTITIONS = 50  # giới hạn số partitions tối đa


# ──────────────────────────────────────────────────────────────
# Topic Vector Utilities
# ──────────────────────────────────────────────────────────────

def _topic_vector(text: str, dim: int = TOPIC_DIM) -> np.ndarray:
    """
    Chuyển text → dense topic vector bằng hashing trick.
    Dùng cho:
      - Tên file (document name embedding)
      - Topics extracted từ LLM
      - Query topics
    Không cần model load → O(n_words) tốc độ cao.
    """
    STOP = {
        "the","a","an","is","are","was","were","be","in","on","at","to",
        "for","of","and","or","with","by","from","this","that","pdf","txt",
        "doc","file","document","page","chapter","section","part",
    }
    words = re.findall(r'\b[a-zA-Z0-9]{2,}\b', text.lower())
    words = [w for w in words if w not in STOP]

    vec = np.zeros(dim, dtype=np.float32)
    for w in words:
        idx  = hash(w) % dim
        # TF weighting: rarer words get higher weight
        vec[idx] += 1.0 / (1.0 + math.log(1 + len(w)))

    norm = np.linalg.norm(vec)
    return vec / norm if norm > 1e-8 else vec


def _dot_product(a: np.ndarray, b: np.ndarray) -> float:
    """Tích vô hướng cosine-normalized."""
    return float(np.dot(a, b))


def _topics_similarity(topics_a: list[str], topics_b: list[str]) -> float:
    """
    Tính similarity giữa 2 tập topics bằng tích vô hướng của
    centroid topic vectors.
    Đây là RelevanceScore(N_i, E, T) trong TARW.
    """
    if not topics_a or not topics_b:
        return 0.0
    vec_a = np.mean([_topic_vector(t) for t in topics_a], axis=0)
    vec_b = np.mean([_topic_vector(t) for t in topics_b], axis=0)
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a < 1e-8 or norm_b < 1e-8:
        return 0.0
    return float(np.dot(vec_a / norm_a, vec_b / norm_b))


# ──────────────────────────────────────────────────────────────
# Partition — tương đương "Peer" trong DRAG
# ──────────────────────────────────────────────────────────────

@dataclass
class Partition:
    """
    1 partition = 1 nhóm documents liên quan về chủ đề.
    Tương đương "Peer" trong DRAG framework.

    Mỗi partition có:
      - partition_id:  UUID
      - file_ids:      set các document thuộc partition này
      - topics:        list topic strings (extracted từ tên file + LLM)
      - topic_vector:  centroid của tất cả topic vectors (dùng cho TARW routing)
      - neighbors:     {partition_id → similarity_score} (PartitionGraph edges)
    """
    partition_id: str
    file_ids:     set[str]     = field(default_factory=set)
    topics:       list[str]    = field(default_factory=list)
    topic_vector: np.ndarray   = field(default_factory=lambda: np.zeros(TOPIC_DIM, dtype=np.float32))
    neighbors:    dict[str, float] = field(default_factory=dict)

    def update_topic_vector(self):
        """Cập nhật centroid topic vector từ danh sách topics."""
        if not self.topics:
            self.topic_vector = np.zeros(TOPIC_DIM, dtype=np.float32)
            return
        vecs = [_topic_vector(t) for t in self.topics]
        centroid = np.mean(vecs, axis=0)
        norm = np.linalg.norm(centroid)
        self.topic_vector = centroid / norm if norm > 1e-8 else centroid

    def to_dict(self) -> dict:
        return {
            "partition_id": self.partition_id,
            "file_ids":     list(self.file_ids),
            "topics":       self.topics,
            "topic_vector": self.topic_vector.tolist(),
            "neighbors":    self.neighbors,
        }

    @staticmethod
    def from_dict(d: dict) -> "Partition":
        p = Partition(
            partition_id=d["partition_id"],
            file_ids=set(d["file_ids"]),
            topics=d["topics"],
            neighbors=d.get("neighbors", {}),
        )
        p.topic_vector = np.array(d["topic_vector"], dtype=np.float32)
        return p


# ──────────────────────────────────────────────────────────────
# PartitionGraph — lưu cấu trúc topo, tương đương P2P network
# ──────────────────────────────────────────────────────────────

class PartitionGraph:
    """
    Đồ thị liên kết giữa các partitions.
    Edge weight = tích vô hướng cosine giữa topic vectors của 2 partition.

    Khi thêm document mới:
      1. Tính topic vector của document từ tên file + topics
      2. Tính dot product với centroid của mỗi partition hiện có
      3. Nếu similarity >= PARTITION_SIMILARITY_THRESHOLD → thêm vào partition đó
      4. Nếu không có partition nào phù hợp → tạo partition mới
      5. Cập nhật edges giữa tất cả partitions

    Persistence: lưu vào JSON file cùng thư mục với ChromaDB.
    """

    def __init__(self, graph_path: Path):
        self.graph_path  = Path(graph_path)
        self._partitions: dict[str, Partition] = {}  # partition_id → Partition
        self._file_to_partition: dict[str, str] = {}  # file_id → partition_id
        self._load()

    # ── Persistence ────────────────────────────────────────────

    def _load(self):
        if self.graph_path.exists():
            try:
                data = json.loads(self.graph_path.read_text(encoding="utf-8"))
                self._partitions = {
                    pid: Partition.from_dict(p)
                    for pid, p in data.get("partitions", {}).items()
                }
                self._file_to_partition = data.get("file_to_partition", {})
                logger.info(
                    f"PartitionGraph loaded: {len(self._partitions)} partitions, "
                    f"{len(self._file_to_partition)} files"
                )
            except Exception as e:
                logger.warning(f"PartitionGraph load lỗi: {e} → khởi tạo mới")

    def _save(self):
        self.graph_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "partitions": {
                pid: p.to_dict()
                for pid, p in self._partitions.items()
            },
            "file_to_partition": self._file_to_partition,
        }
        self.graph_path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    # ── Add document to graph ──────────────────────────────────

    def add_document(
        self,
        file_id:   str,
        file_name: str,
        topics:    list[str],
    ) -> str:
        """
        Phân vùng document vào partition phù hợp nhất
        bằng tích vô hướng topic vectors.

        Trả về partition_id được gán.
        """
        # Remove từ partition cũ nếu đã tồn tại
        if file_id in self._file_to_partition:
            old_pid = self._file_to_partition[file_id]
            if old_pid in self._partitions:
                self._partitions[old_pid].file_ids.discard(file_id)

        # Tính topic vector của document mới
        all_topics = [file_name] + topics
        doc_vec    = np.mean([_topic_vector(t) for t in all_topics], axis=0)
        norm       = np.linalg.norm(doc_vec)
        doc_vec    = doc_vec / norm if norm > 1e-8 else doc_vec

        # Tìm partition có similarity cao nhất
        best_pid   = None
        best_score = PARTITION_SIMILARITY_THRESHOLD

        for pid, partition in self._partitions.items():
            score = _dot_product(doc_vec, partition.topic_vector)
            if score > best_score:
                best_score = score
                best_pid   = pid

        if best_pid is None:
            # Tạo partition mới
            best_pid = str(uuid.uuid4())[:8]
            self._partitions[best_pid] = Partition(
                partition_id=best_pid,
                file_ids=set(),
                topics=[],
            )
            logger.debug(f"Tạo partition mới: {best_pid}")

        # Gán document vào partition
        p = self._partitions[best_pid]
        p.file_ids.add(file_id)
        p.topics = list(set(p.topics + all_topics))[:20]  # giữ top 20 topics
        p.update_topic_vector()

        self._file_to_partition[file_id] = best_pid

        # Cập nhật edges trong đồ thị
        self._rebuild_edges()
        self._save()

        logger.info(
            f"Document '{file_name}' → partition {best_pid} "
            f"(similarity={best_score:.3f})"
        )
        return best_pid

    def remove_document(self, file_id: str):
        """Xóa document khỏi partition và cập nhật graph."""
        pid = self._file_to_partition.pop(file_id, None)
        if pid and pid in self._partitions:
            p = self._partitions[pid]
            p.file_ids.discard(file_id)
            if not p.file_ids:
                del self._partitions[pid]
                logger.debug(f"Partition {pid} rỗng → xóa")
            else:
                p.update_topic_vector()
            self._rebuild_edges()
            self._save()

    def _rebuild_edges(self):
        """
        Tính lại tất cả edges dựa trên tích vô hướng topic vectors.
        O(n²) — acceptable vì MAX_PARTITIONS <= 50.
        """
        pids = list(self._partitions.keys())
        for i, pid_a in enumerate(pids):
            self._partitions[pid_a].neighbors = {}
            for pid_b in pids:
                if pid_a == pid_b:
                    continue
                score = _dot_product(
                    self._partitions[pid_a].topic_vector,
                    self._partitions[pid_b].topic_vector,
                )
                if score >= PARTITION_SIMILARITY_THRESHOLD:
                    self._partitions[pid_a].neighbors[pid_b] = float(score)

    # ── Accessors ──────────────────────────────────────────────

    def get_partition(self, pid: str) -> Partition | None:
        return self._partitions.get(pid)

    def get_partition_for_file(self, file_id: str) -> Partition | None:
        pid = self._file_to_partition.get(file_id)
        return self._partitions.get(pid) if pid else None

    def all_partitions(self) -> list[Partition]:
        return list(self._partitions.values())

    def partition_count(self) -> int:
        return len(self._partitions)

    def stats(self) -> dict:
        return {
            "partitions": self.partition_count(),
            "files":      len(self._file_to_partition),
            "partition_details": [
                {
                    "id":         p.partition_id,
                    "files":      len(p.file_ids),
                    "topics":     p.topics[:5],
                    "n_neighbors": len(p.neighbors),
                }
                for p in self._partitions.values()
            ],
        }


# ──────────────────────────────────────────────────────────────
# ExpertiseCache — cache (partition, topics) như trong DRAG
# ──────────────────────────────────────────────────────────────

class ExpertiseCache:
    """
    Cache lưu expertise của các partitions theo bài báo:
      E = {(p_i, T)}  (Algorithm 1, line 12)

    Khi partition p_i trả về kết quả relevant:
      → E.add(p_i, query_topics)

    Khi routing query mới:
      → score(partition) = similarity(partition.topics, query_topics)
                         + bonus nếu partition đã có trong E

    Cache được persist giữa các sessions để TARW hội tụ
    nhanh hơn theo thời gian (Figure 4 trong bài báo).
    """

    def __init__(self, cache_path: Path):
        self.cache_path = Path(cache_path)
        # {partition_id → list of topic lists}
        self._data: dict[str, list[list[str]]] = {}
        self._load()

    def _load(self):
        if self.cache_path.exists():
            try:
                self._data = json.loads(
                    self.cache_path.read_text(encoding="utf-8")
                )
            except Exception:
                self._data = {}

    def _save(self):
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self._data, ensure_ascii=False),
            encoding="utf-8",
        )

    def record_success(self, partition_id: str, topics: list[str]):
        """Ghi lại partition đã trả về kết quả relevant với topics này."""
        if partition_id not in self._data:
            self._data[partition_id] = []
        self._data[partition_id].append(topics)
        # Giữ tối đa 50 records per partition
        self._data[partition_id] = self._data[partition_id][-50:]
        self._save()

    def score_partition(
        self,
        partition: Partition,
        query_topics: list[str],
    ) -> float:
        """
        RelevanceScore(N_i, E, T) từ Algorithm 1.
        = dot product(partition.topic_vector, query_topic_vector)
        + expertise_bonus nếu partition đã proven relevant
        """
        base_score = _topics_similarity(partition.topics, query_topics)

        # Expertise bonus từ cache
        if partition.partition_id in self._data:
            past_topics_list = self._data[partition.partition_id]
            if past_topics_list:
                # Average similarity của query với past successful queries
                bonuses = [
                    _topics_similarity(query_topics, past)
                    for past in past_topics_list[-10:]
                ]
                bonus = sum(bonuses) / len(bonuses) * 0.3
                return min(1.0, base_score + bonus)

        return base_score

    def clear(self):
        self._data = {}
        self._save()

    def stats(self) -> dict:
        return {
            "cached_partitions": len(self._data),
            "total_records":     sum(len(v) for v in self._data.values()),
        }


# ──────────────────────────────────────────────────────────────
# TARWRetriever — Algorithm 1 từ bài báo
# ──────────────────────────────────────────────────────────────

@dataclass
class TARWResult:
    """Kết quả của 1 lần TARW retrieve."""
    chunks:          list[dict]
    partitions_visited: list[str]
    hops:            int
    messages:        int         # số "messages" tương đương (hops * k)
    hit_partition:   str | None  # partition nào trả về kết quả
    query_topics:    list[str]


class TARWRetriever:
    """
    Topic-Aware Random Walk Retriever.
    Adapt từ Algorithm 1 (bài báo arXiv:2505.00443) cho single-node GRAG.

    Thay vì walk qua P2P network, TARW walk qua PartitionGraph:
      - Mỗi "hop" = query 1 partition trong ChromaDB
      - "Message" = 1 partition query
      - Routing quyết định bằng tích vô hướng topic vectors + ExpertiseCache

    Tối ưu tốc độ so với brute-force:
      - Không scan toàn bộ ChromaDB
      - Chỉ query partitions có topic similarity cao với query
      - Dừng ngay khi tìm được kết quả relevant (early stopping)
      - ExpertiseCache tích lũy → TARW hội tụ nhanh hơn theo thời gian
    """

    def __init__(
        self,
        vector_store,           # VectorStore
        partition_graph:  PartitionGraph,
        expertise_cache:  ExpertiseCache,
        h_max:   int   = TARW_H_MAX,
        k:       int   = TARW_K,
        theta:   float = TARW_THETA,
    ):
        self.vs      = vector_store
        self.graph   = partition_graph
        self.cache   = expertise_cache
        self.h_max   = h_max
        self.k       = k
        self.theta   = theta

    def retrieve(
        self,
        query_embedding: np.ndarray,
        query_topics:    list[str],
        top_k:           int = 4,
    ) -> TARWResult:
        """
        Algorithm 1: Topic-Aware Random Walk.

        Args:
          query_embedding: vector của query (từ ColBERTEncoder)
          query_topics:    topics extracted từ query (string list)
          top_k:           số chunks muốn trả về

        Returns:
          TARWResult với chunks, stats về walk
        """
        partitions = self.graph.all_partitions()
        if not partitions:
            logger.warning("TARW: không có partitions nào → fallback toàn DB")
            return self._fallback(query_embedding, top_k, query_topics)

        # ── Init (Algorithm 1, lines 2-4) ──────────────────────
        # Chọn partition khởi đầu: partition có topic similarity cao nhất
        start = max(
            partitions,
            key=lambda p: self.cache.score_partition(p, query_topics),
        )

        visited: set[str]         = set()
        queue:   deque            = deque()
        exp_cache: dict[str, list[str]] = {}    # E trong algorithm
        messages_sent: int        = 0

        queue.append((start.partition_id, 0))
        visited.add(start.partition_id)

        # ── Walk (Algorithm 1, lines 5-22) ─────────────────────
        while queue:
            pid, hop = queue.popleft()

            # Line 7-8: hop limit
            if hop >= self.h_max:
                continue

            partition = self.graph.get_partition(pid)
            if not partition:
                continue

            # Line 10: QueryLocal(p_i, q) → query ChromaDB filtered by partition
            messages_sent += 1
            local_chunks = self._query_partition(
                partition, query_embedding, top_k=top_k * 2
            )

            if not local_chunks:
                # Không có chunks → tiếp tục walk
                pass
            else:
                # Line 11: Relevance(K_i, q) >= θ ?
                best_score = max(c["score"] for c in local_chunks)

                if best_score >= self.theta:
                    # Line 12: E ← E ∪ {(p_i, T)}
                    exp_cache[pid] = query_topics
                    self.cache.record_success(pid, query_topics)

                    # Line 13: return PrivacyFilter(K_i)
                    # (PrivacyFilter = giữ nguyên, không có sensitive data)
                    logger.debug(
                        f"TARW hit: partition={pid}, "
                        f"hop={hop}, score={best_score:.3f}"
                    )
                    return TARWResult(
                        chunks=local_chunks[:top_k],
                        partitions_visited=list(visited),
                        hops=hop + 1,
                        messages=messages_sent,
                        hit_partition=pid,
                        query_topics=query_topics,
                    )

            # Lines 15-21: Select next neighbors
            neighbors_unvisited = {
                nid: score
                for nid, score in partition.neighbors.items()
                if nid not in visited
            }

            if not neighbors_unvisited:
                continue

            # Line 16: RelevanceScore(N_i, E, T)
            # = topic similarity + expertise bonus từ cache
            neighbor_scores = {}
            for nid, _ in neighbors_unvisited.items():
                n_partition = self.graph.get_partition(nid)
                if n_partition:
                    neighbor_scores[nid] = self.cache.score_partition(
                        n_partition, query_topics
                    )

            # Line 17: SelectTopK
            top_neighbors = sorted(
                neighbor_scores.items(),
                key=lambda x: x[1],
                reverse=True,
            )[:self.k]

            # Lines 18-21: enqueue
            for nid, _ in top_neighbors:
                visited.add(nid)
                queue.append((nid, hop + 1))

        # Line 23: return ∅ → fallback toàn DB
        logger.debug(
            f"TARW exhausted ({messages_sent} messages, "
            f"{len(visited)} partitions visited) → fallback"
        )
        fallback = self._fallback(query_embedding, top_k, query_topics)
        fallback.partitions_visited = list(visited)
        fallback.hops      = self.h_max
        fallback.messages  = messages_sent
        return fallback

    def _query_partition(
        self,
        partition:       Partition,
        query_embedding: np.ndarray,
        top_k:           int,
    ) -> list[dict]:
        """
        QueryLocal(p_i, q): query ChromaDB chỉ trong partition này.
        Filter bằng file_ids của partition.
        """
        if not partition.file_ids:
            return []

        file_ids_list = list(partition.file_ids)

        # ChromaDB where filter: file_id in partition.file_ids
        if len(file_ids_list) == 1:
            where = {"file_id": {"$eq": file_ids_list[0]}}
        else:
            where = {"file_id": {"$in": file_ids_list}}

        try:
            return self.vs.query(query_embedding, top_k=top_k, where=where)
        except Exception as e:
            logger.error(f"TARW query partition {partition.partition_id}: {e}")
            return []

    def _fallback(
        self,
        query_embedding: np.ndarray,
        top_k:           int,
        query_topics:    list[str],
    ) -> TARWResult:
        """Fallback: query toàn bộ ChromaDB (không filter partition)."""
        chunks = self.vs.query(query_embedding, top_k=top_k)
        return TARWResult(
            chunks=chunks,
            partitions_visited=[],
            hops=0,
            messages=1,
            hit_partition=None,
            query_topics=query_topics,
        )


# ──────────────────────────────────────────────────────────────
# Topic Extractor — dùng Gemma4 hoặc TF-IDF heuristic
# ──────────────────────────────────────────────────────────────

TOPIC_EXTRACT_PROMPT = """Extract 3-5 main topics from this text for search indexing.
Topics should be 1-3 words each, specific and technical.
Output ONLY a comma-separated list, no preamble.

Text:
{text}

Topics:"""


def extract_topics(
    text:    str,
    llm_fn:  "Callable[[str], str] | None" = None,
    n:       int = 5,
) -> list[str]:
    """
    Extract topics từ text.
    LLM path: Gemma4 cho kết quả chính xác hơn.
    Heuristic fallback: TF-IDF top-N words.
    """
    if llm_fn is not None:
        try:
            raw    = llm_fn(TOPIC_EXTRACT_PROMPT.format(text=text[:1000]))
            topics = [t.strip() for t in re.split(r'[,\n]', raw) if t.strip()]
            if topics:
                return topics[:n]
        except Exception:
            pass

    # Heuristic: top-N TF-IDF words
    STOP = {
        "the","a","an","is","are","was","were","be","been","in","on","at",
        "to","for","of","and","or","with","by","from","this","that","these",
        "those","it","its","we","our","they","their","have","has","had",
        "do","does","did","will","would","can","could","not","but","as",
        "if","so","than","then","when","where","which","what","who","how",
        "also","more","such","may","into","over","after","before","between",
    }
    words = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
    freq  = Counter(w for w in words if w not in STOP)
    return [w for w, _ in freq.most_common(n)]
