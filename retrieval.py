"""
GRAG Retrieval Enhancement
===========================
Modules:
  1. QueryTranslator  — Multi-query, HyDE, Decomposition, Step-back
  2. QueryRouter      — Intent detection → strategy selection
  3. RRFScorer        — Reciprocal Rank Fusion
  4. CRAGLoop         — Corrective RAG
  5. AdaptiveRAG      — Kết hợp tất cả
"""
from __future__ import annotations

import re
import math
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# Data models
# ──────────────────────────────────────────────────────────────

@dataclass
class RetrievedChunk:
    text:        str
    metadata:    dict
    score:       float     # cosine similarity
    rrf_score:   float = 0.0
    rank:        int   = 0


@dataclass
class QueryPlan:
    original:    str
    sub_queries: list[str]
    intent:      str    = "general"
    strategy:    str    = "multi_query"
    filter:      str | None = None
    hyde_doc:    str    = ""


# ──────────────────────────────────────────────────────────────
# 1. Query Translator
# ──────────────────────────────────────────────────────────────

class QueryTranslator:
    """
    Biến đổi query gốc → nhiều sub-queries để tăng recall.
    Không dùng LLM cho step này (tốc độ) — dùng heuristics + templates.
    LLM chỉ được gọi cho HyDE (tuỳ chọn).
    """

    def __init__(self, n_queries: int = 3, hyde_enabled: bool = True):
        self.n_queries    = n_queries
        self.hyde_enabled = hyde_enabled

    def translate(
        self,
        query: str,
        intent: str = "general",
        llm_fn: Callable[[str], str] | None = None,
    ) -> list[str]:
        """
        Trả về list sub-queries (bao gồm query gốc).
        """
        queries = [query]

        # Multi-query: tạo biến thể
        variants = self._generate_variants(query, intent)
        queries.extend(variants[:self.n_queries - 1])

        # HyDE nếu có LLM function
        if self.hyde_enabled and llm_fn is not None:
            try:
                hyde = self._generate_hyde(query, llm_fn)
                if hyde and hyde not in queries:
                    queries.append(hyde)
            except Exception as e:
                logger.warning(f"HyDE thất bại: {e}")

        return queries

    def _generate_variants(self, query: str, intent: str) -> list[str]:
        """Tạo sub-queries bằng heuristics."""
        variants = []
        q = query.strip()

        # Decomposition: tách điều kiện phức tạp
        if " and " in q.lower() or " và " in q.lower():
            parts = re.split(r'\s+(?:and|và)\s+', q, flags=re.IGNORECASE)
            variants.extend(p.strip() for p in parts if p.strip() != q)

        # Step-back: tổng quát hóa
        step_back = self._step_back(q)
        if step_back != q:
            variants.append(step_back)

        # Intent-based templates
        if intent == "formula":
            variants.append(f"mathematical derivation of {q}")
            variants.append(f"formula equation {q}")
        elif intent == "comparative":
            variants.append(f"difference between {q}")
            variants.append(f"comparison {q}")
        elif intent == "factual":
            variants.append(f"definition of {q}")
            variants.append(f"what is {q}")

        # Keyword expansion
        keywords = self._extract_keywords(q)
        if keywords:
            variants.append(" ".join(keywords))

        return variants[:self.n_queries]

    @staticmethod
    def _step_back(query: str) -> str:
        """Tổng quát hóa query để chạm vào concept rộng hơn."""
        replacements = [
            (r'\b(specific|exact|precise)\b\s+', ''),
            (r'\bhow to\b', 'method for'),
            (r'\bwhat is the\b', 'overview of'),
            (r'\bcompute\b', 'explain'),
            (r'\bcalculate\b', 'describe'),
        ]
        result = query
        for pattern, repl in replacements:
            result = re.sub(pattern, repl, result, flags=re.IGNORECASE)
        return result.strip()

    @staticmethod
    def _extract_keywords(query: str) -> list[str]:
        """Extract keywords bỏ stop words."""
        stop_words = {
            "the", "a", "an", "is", "are", "was", "were",
            "what", "how", "why", "when", "where", "who",
            "in", "on", "at", "to", "for", "of", "and", "or",
            "it", "this", "that", "these", "those",
        }
        words = re.findall(r'\b[a-zA-Z]{3,}\b', query.lower())
        return [w for w in words if w not in stop_words][:6]

    @staticmethod
    def _generate_hyde(query: str, llm_fn: Callable[[str], str]) -> str:
        """
        HyDE: dùng LLM sinh 1 đoạn văn giả làm document tham chiếu.
        Nhiều token gần nhau hơn → tích vô hướng lớn hơn.
        """
        prompt = (
            f"Write a short technical paragraph (2-3 sentences) that would "
            f"directly answer this question: '{query}'. "
            f"Be concise and factual. No preamble."
        )
        return llm_fn(prompt)


# ──────────────────────────────────────────────────────────────
# 2. Query Router
# ──────────────────────────────────────────────────────────────

ROUTE_RULES = [
    # (pattern, intent)
    (re.compile(r'\\|\$.*\$|derive|integral|equation|formula|laplace|fourier|matrix', re.I),
     "formula"),
    (re.compile(r'\bvs\b|\bversus\b|compare|difference|contrast|better|worse', re.I),
     "comparative"),
    (re.compile(r'\btable\b|\brow\b|\bcolumn\b|\bdata\b.*\btable\b', re.I),
     "table"),
    (re.compile(r'define|what is|meaning|definition|explain briefly', re.I),
     "factual"),
]

STRATEGY_MAP = {
    "formula":     {"strategy": "formula_first",  "filter": "FORMULA"},
    "comparative": {"strategy": "multi_query",    "filter": None},
    "table":       {"strategy": "single_query",   "filter": "TABLE"},
    "factual":     {"strategy": "single_query",   "filter": "TEXT"},
    "general":     {"strategy": "multi_query",    "filter": None},
}


class QueryRouter:
    """Phát hiện intent và chọn strategy retrieval."""

    def route(self, query: str) -> dict:
        intent = self._detect_intent(query)
        config = STRATEGY_MAP[intent].copy()
        config["intent"] = intent
        config["query"]  = query
        return config

    @staticmethod
    def _detect_intent(query: str) -> str:
        for pattern, intent in ROUTE_RULES:
            if pattern.search(query):
                return intent
        return "general"


# ──────────────────────────────────────────────────────────────
# 3. RRF Scorer — Reciprocal Rank Fusion
# ──────────────────────────────────────────────────────────────

class RRFScorer:
    """
    Kết hợp kết quả từ nhiều sub-queries bằng RRF.
    score(d) = Σ 1 / (k + rank_i(d))
    """

    def __init__(self, k: int = 60):
        self.k = k

    def fuse(
        self,
        ranked_lists: list[list[RetrievedChunk]],
    ) -> list[RetrievedChunk]:
        """
        ranked_lists: mỗi phần tử là 1 list kết quả đã rank từ 1 sub-query.
        Trả về merged list, sort theo rrf_score giảm dần.
        """
        score_map:   dict[str, float] = defaultdict(float)
        chunk_map:   dict[str, RetrievedChunk] = {}

        for ranked in ranked_lists:
            for rank, chunk in enumerate(ranked, start=1):
                doc_id = self._chunk_id(chunk)
                score_map[doc_id]  += 1.0 / (self.k + rank)
                if doc_id not in chunk_map:
                    chunk_map[doc_id] = chunk

        # Gắn rrf_score vào chunk objects
        results = []
        for doc_id, rrf_score in score_map.items():
            c = chunk_map[doc_id]
            c.rrf_score = rrf_score
            results.append(c)

        results.sort(key=lambda x: x.rrf_score, reverse=True)

        for i, c in enumerate(results):
            c.rank = i + 1

        return results

    @staticmethod
    def _chunk_id(chunk: RetrievedChunk) -> str:
        meta = chunk.metadata
        return (
            f"{meta.get('file_id','?')}::"
            f"{meta.get('page',0)}::"
            f"{meta.get('chunk_index',0)}"
        )


# ──────────────────────────────────────────────────────────────
# 4. CRAG — Corrective RAG
# ──────────────────────────────────────────────────────────────

class CRAGLoop:
    """
    Vòng loop đánh giá chất lượng retrieval.
    Nếu RRF score thấp → augment query và retry.
    """

    def __init__(
        self,
        relevance_threshold: float = 0.45,
        max_retries:         int   = 2,
    ):
        self.threshold   = relevance_threshold
        self.max_retries = max_retries

    def evaluate(self, chunks: list[RetrievedChunk], query: str) -> tuple[bool, float]:
        """
        Trả về (is_relevant, best_score).
        is_relevant=True nếu score vượt threshold.
        """
        if not chunks:
            return False, 0.0
        best = chunks[0].rrf_score if chunks[0].rrf_score > 0 else chunks[0].score
        return best >= self.threshold, best

    def augment_query(
        self,
        query: str,
        attempt: int,
        llm_fn: Callable[[str], str] | None = None,
    ) -> str:
        """
        Sinh query bổ sung cho lần retry.
        Attempt 1: thêm từ khoá tổng quát hóa
        Attempt 2: dùng HyDE nếu có LLM
        """
        if attempt == 1:
            # Step-back
            return QueryTranslator._step_back(query)
        elif attempt == 2 and llm_fn is not None:
            try:
                return QueryTranslator._generate_hyde(query, llm_fn)
            except Exception:
                pass
        # Fallback: thêm "explain" prefix
        return f"explain {query}"


# ──────────────────────────────────────────────────────────────
# 5. Adaptive RAG — orchestrator
# ──────────────────────────────────────────────────────────────

class AdaptiveRAG:
    """
    Kết hợp Router + Translator + RRF + CRAG.
    Logic:
      1. Route query → intent + strategy
      2. Translate → sub-queries
      3. Embed + retrieve mỗi sub-query
      4. RRF fusion
      5. CRAG evaluate → nếu kém → retry (tối đa max_retries lần)
      6. Trả về chunks với RRF scores
    """

    def __init__(
        self,
        encoder,           # ColBERTEncoder
        vector_store,      # VectorStore
        config,            # GRAGConfig
    ):
        self.encoder     = encoder
        self.vs          = vector_store
        self.cfg         = config
        self.router      = QueryRouter()
        self.translator  = QueryTranslator(
            n_queries=config.multi_query_n,
            hyde_enabled=config.hyde_enabled,
        )
        self.rrf         = RRFScorer(k=config.rrf_k)
        self.crag        = CRAGLoop(
            relevance_threshold=config.crag_threshold,
            max_retries=config.crag_max_retries,
        )

    def retrieve(
        self,
        query: str,
        llm_fn: Callable[[str], str] | None = None,
    ) -> tuple[list[RetrievedChunk], QueryPlan]:
        """
        Entry point — trả về (chunks, plan).
        """
        route = self.router.route(query)
        plan  = QueryPlan(
            original=query,
            sub_queries=[],
            intent=route["intent"],
            strategy=route["strategy"],
            filter=route.get("filter"),
        )

        sub_queries = self.translator.translate(
            query,
            intent=plan.intent,
            llm_fn=llm_fn,
        )
        plan.sub_queries = sub_queries

        # CRAG loop
        best_chunks = []
        attempt = 0

        while attempt <= self.crag.max_retries:
            all_ranked = self._retrieve_multi(sub_queries, plan.filter)
            fused = self.rrf.fuse(all_ranked)

            is_relevant, score = self.crag.evaluate(fused, query)
            if is_relevant or attempt >= self.crag.max_retries:
                best_chunks = fused
                break

            # Augment và retry
            logger.info(
                f"CRAG retry {attempt+1}: score={score:.3f} < {self.crag.threshold}"
            )
            augmented = self.crag.augment_query(query, attempt + 1, llm_fn)
            sub_queries = list(set(sub_queries + [augmented]))
            plan.sub_queries = sub_queries
            attempt += 1

        return best_chunks[:self.cfg.top_k_final], plan

    def _retrieve_multi(
        self,
        sub_queries: list[str],
        region_filter: str | None,
    ) -> list[list[RetrievedChunk]]:
        """Embed + retrieve cho từng sub-query."""
        where = {"region_type": {"$eq": region_filter}} if region_filter else None

        all_ranked = []
        for q in sub_queries:
            emb = self.encoder.encode_query(q)
            raw = self.vs.query(emb, top_k=self.cfg.top_k_retrieve, where=where)
            ranked = [
                RetrievedChunk(
                    text=r["text"],
                    metadata=r["metadata"],
                    score=r["score"],
                )
                for r in raw
            ]
            all_ranked.append(ranked)

        return all_ranked
