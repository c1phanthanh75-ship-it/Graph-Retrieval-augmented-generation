"""
GRAG Configuration
=================
Toàn bộ hằng số và cấu hình hệ thống.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


# ─────────────── Paths ───────────────
BASE_DIR        = Path(__file__).parent
CHROMA_DIR      = BASE_DIR / "storage" / "chroma"
MANIFEST_PATH   = BASE_DIR / "storage" / "manifest.json"
FORMULA_CACHE   = BASE_DIR / "storage" / "formula_cache.json"

# ─────────────── Region Types ────────
RegionType = Literal["TEXT", "FORMULA", "TABLE", "IMAGE"]

# ─────────────── OCR ─────────────────
PADDLE_LANG     = "en"          # "en" | "ch" | "vi" — change for multi-lang
PADDLE_USE_GPU  = False
PADDLE_REC_BATCH = 8

# ─────────────── Chunking ────────────
CHUNK_STRATEGY_TEXT     = "word"    # "word" | "subword"
MAX_CHUNK_WORDS         = 200
CHUNK_OVERLAP_WORDS     = 30
FORMULA_KEEP_WHOLE      = True      # formulas are never split

# ─────────────── ColBERT ─────────────
COLBERT_MODEL           = "colbert-ir/colbertv2.0"
COLBERT_DIM             = 128
COLBERT_MAX_LEN         = 512

# ─────────────── ChromaDB ────────────
CHROMA_COLLECTION       = "grag_documents"
EMBED_DIM               = 128      # must match ColBERT output dim
TOP_K_RETRIEVE          = 8        # candidates before rerank
TOP_K_FINAL             = 4        # docs returned to LLM

# ─────────────── LLM (Ollama / Gemma4) ───────────
LLM_MODEL               = "gemma4:e4b"
LLM_BASE_URL            = "http://localhost:11434/api/generate"
LLM_CONTEXT_WINDOW      = 8192
LLM_MAX_TOKENS          = 1024
LLM_TEMPERATURE         = 0.1

# ─────────────── Query Translation ───────────────
MULTI_QUERY_N           = 3         # số lượng sub-queries
RRF_K                   = 60        # hằng số RRF
HYDE_ENABLED            = True      # có dùng HyDE không

# ─────────────── Routing intents ────────────────
ROUTE_INTENTS = {
    "formula":     {"strategy": "formula_first",   "filter": "FORMULA"},
    "comparative": {"strategy": "multi_query",     "filter": None},
    "factual":     {"strategy": "single_query",    "filter": "TEXT"},
    "table":       {"strategy": "single_query",    "filter": "TABLE"},
    "general":     {"strategy": "multi_query",     "filter": None},
}

# ─────────────── CRAG thresholds ─────────────────
CRAG_RELEVANCE_THRESHOLD = 0.45     # dưới ngưỡng → trigger lại
CRAG_MAX_RETRIES         = 2

# ─────────────── JSON Schema output (rag_llm mode) ──
RAG_LLM_SCHEMA = {
    "name": "rag_answer",
    "description": "Kết quả từ GRAG pipeline — dùng làm tool calling cho LLM khác",
    "strict": True,
    "parameters": {
        "type": "object",
        "required": [
            "answer", "confidence", "sources",
            "chunks_used", "query_translated", "retrieval_score", "mode"
        ],
        "additionalProperties": False,
        "properties": {
            "answer":           {"type": "string",  "description": "Câu trả lời cuối cùng"},
            "confidence":       {"type": "number",  "description": "Độ tự tin 0-1"},
            "sources":          {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["file", "page", "region_type", "rrf_score"],
                    "additionalProperties": False,
                    "properties": {
                        "file":        {"type": "string"},
                        "page":        {"type": "integer"},
                        "region_type": {"type": "string"},
                        "rrf_score":   {"type": "number"},
                        "snippet":     {"type": "string"}
                    }
                }
            },
            "chunks_used":      {"type": "integer", "description": "Số chunks dùng để sinh"},
            "query_translated": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Các sub-query sau translation"
            },
            "retrieval_score":  {"type": "number",  "description": "RRF score cao nhất"},
            "mode":             {"type": "string",  "enum": ["indexing", "raw_rag", "rag_llm"]}
        }
    }
}


@dataclass
class GRAGConfig:
    """Runtime config — có thể override khi khởi tạo."""
    chroma_dir:          Path    = field(default_factory=lambda: CHROMA_DIR)
    manifest_path:       Path    = field(default_factory=lambda: MANIFEST_PATH)
    paddle_lang:         str     = PADDLE_LANG
    paddle_use_gpu:      bool    = PADDLE_USE_GPU
    colbert_model:       str     = COLBERT_MODEL
    chunk_max_words:     int     = MAX_CHUNK_WORDS
    chunk_overlap:       int     = CHUNK_OVERLAP_WORDS
    top_k_retrieve:      int     = TOP_K_RETRIEVE
    top_k_final:         int     = TOP_K_FINAL
    llm_model:           str     = LLM_MODEL
    llm_url:             str     = LLM_BASE_URL
    multi_query_n:       int     = MULTI_QUERY_N
    rrf_k:               int     = RRF_K
    hyde_enabled:        bool    = HYDE_ENABLED
    crag_threshold:      float   = CRAG_RELEVANCE_THRESHOLD
    crag_max_retries:    int     = CRAG_MAX_RETRIES

    def __post_init__(self):
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
