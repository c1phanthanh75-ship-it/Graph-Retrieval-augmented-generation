# GRAG — Grounded Retrieval-Augmented Generation

Hệ thống RAG tối ưu với **3 chế độ** chạy, tích hợp **PaddleOCR**, **ColBERT**, **Gemma4:e4b**, và xử lý công thức **LaTeX**.

---

## Kiến trúc tổng quan

```
PDF / Text
    │
    ▼
┌─────────────────────────────────────────────────────┐
│  OCR Layer (PaddleOCR)                              │
│  ┌─────────────────────────────────────────────┐   │
│  │ PDF có text layer? → extract trực tiếp      │   │
│  │ PDF scan?          → PaddleOCR batch infer  │   │
│  │ Region classifier  → TEXT / FORMULA / TABLE │   │
│  │ Formula → LaTeX converter                   │   │
│  └─────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────┘
    │
    ▼ TextBlock list
┌─────────────────────────────────────────────────────┐
│  Chunking                                           │
│  TEXT/TABLE  → word chunking (max=200, overlap=30)  │
│  FORMULA     → giữ nguyên toàn bộ đoạn             │
└─────────────────────────────────────────────────────┘
    │
    ▼ chunks
┌─────────────────────────────────────────────────────┐
│  ColBERT Encoder                                    │
│  token → embedding matrix → mean pooling → L2 norm │
│  Late-interaction: MaxSim(Q_tokens, D_tokens)       │
│  Fallback: TF-IDF hashing nếu model không load được│
└─────────────────────────────────────────────────────┘
    │
    ▼ vectors (dim=128)
┌───────────────────┐     ┌───────────────────┐
│   ChromaDB        │     │   Manifest JSON   │
│   (HNSW cosine)   │     │   (file metadata) │
└───────────────────┘     └───────────────────┘

─────────────── QUERY TIME ───────────────────────────

Query
  │
  ▼
┌─────────────────────────────────────────────────────┐
│  AdaptiveRAG                                        │
│  1. QueryRouter    → intent + strategy + filter     │
│  2. QueryTranslator→ multi-query + HyDE + step-back │
│  3. ColBERT embed  → mỗi sub-query                 │
│  4. ChromaDB query → top-k per sub-query            │
│  5. RRF fusion     → score(d)=Σ 1/(k+rank_i(d))    │
│  6. CRAG loop      → evaluate → retry nếu kém      │
└─────────────────────────────────────────────────────┘
    │
    ▼ chunks + scores
┌─────────────────────────────────────────────────────┐
│  Output                                             │
│  raw_rag → chunks JSON (no LLM)                    │
│  rag_llm → Gemma4 synthesis → JSON schema          │
└─────────────────────────────────────────────────────┘
```

---

## Cấu trúc file

```
grag/
├── __init__.py
├── __main__.py      CLI entry point
├── config.py        Hằng số & GRAGConfig
├── ocr.py           PaddleOCR + region classifier + LaTeX converter
├── colbert.py       ColBERT tokenizer + encoder + MaxSim
├── storage.py       ChromaDB wrapper + Manifest JSON
├── retrieval.py     QueryRouter, QueryTranslator, RRF, CRAG, AdaptiveRAG
├── llm.py           Ollama/Gemma4 client + prompt templates
├── pipeline.py      Main GRAG class — 3 modes
└── test_grag.py     17 unit tests
```

---

## Cài đặt

```bash
pip install paddlepaddle paddleocr chromadb transformers torch sentencepiece
# Optional: PyMuPDF để convert PDF→image nhanh hơn
pip install pymupdf
# Optional: LLM (cài Ollama)
ollama pull gemma4:e4b
```

---

## Sử dụng

### Python API

```python
from grag.pipeline import GRAG

g = GRAG()

# ── Mode 1: Indexing ──────────────────────────────────
# PDF
result = g.run(mode="indexing", pdf_path="paper.pdf")
# {status: "ok", chunks_indexed: 142, file_id: "abc123..."}

# Plain text
result = g.run(mode="indexing", text="...", file_name="doc.txt")

# Force reindex
result = g.run(mode="indexing", pdf_path="paper.pdf", force_reindex=True)


# ── Mode 2: raw_rag ───────────────────────────────────
result = g.run(mode="raw_rag", query="attention mechanism")
# {
#   mode: "raw_rag",
#   query: "...",
#   chunks: [{text, metadata, score, rrf_score, rank}, ...],
#   query_plan: {sub_queries, intent, strategy, filter}
# }


# ── Mode 3: rag_llm ───────────────────────────────────
result = g.run(mode="rag_llm", query="Derive Laplace transform")
# {
#   mode: "rag_llm",
#   answer: "...",
#   confidence: 0.87,
#   sources: [{file, page, region_type, rrf_score, snippet}],
#   chunks_used: 4,
#   query_translated: ["...", "..."],
#   retrieval_score: 0.023456
# }


# ── Tool calling schema ───────────────────────────────
schema = GRAG.get_tool_schema()
# JSON schema cho OpenAI/Anthropic function calling
```

### CLI

```bash
# Index
python -m grag index paper.pdf
python -m grag index *.pdf --force

# Query
python -m grag query "What is transformer?" --mode raw_rag
python -m grag query "Derive Laplace transform" --mode rag_llm

# Stats
python -m grag stats

# Tool schema
python -m grag schema
```

---

## 3 Chế độ chi tiết

### `indexing`

| Bước | Module | Tối ưu |
|------|--------|--------|
| OCR | `GRAGOCREngine` | Text layer → skip OCR; PaddleOCR batch inference |
| Region classify | `_classify_text_block` | O(1) regex heuristics |
| Chunking | `ColBERTTokenizer` | Word-level (200 words, overlap 30); Formula → giữ nguyên |
| Encode | `ColBERTEncoder` | Batch 32; float16 nếu CUDA; TF-IDF fallback |
| Store | `VectorStore` + `Manifest` | ChromaDB HNSW cosine; manifest JSON |

### `raw_rag`

Trả về chunks **không qua LLM** — hữu ích cho evaluation, re-ranking downstream, hay pipeline tự xử lý.

| Bước | Module |
|------|--------|
| Intent routing | `QueryRouter` |
| Multi-query | `QueryTranslator` |
| HyDE (nếu có LLM) | `QueryTranslator._generate_hyde` |
| Embed | `ColBERTEncoder.encode_query` |
| Retrieve | `VectorStore.query` với filter theo region_type |
| RRF fusion | `RRFScorer.fuse` |
| CRAG loop | `CRAGLoop.evaluate` → retry nếu score < threshold |

### `rag_llm`

Full pipeline → JSON schema cho **tool calling**.

Thêm bước sau `raw_rag`:
- `LLMClient.rag_answer` — Gemma4 synthesis từ chunks
- `LLMClient.evaluate_relevance` — LLM-as-judge confidence score
- Output conform `RAG_LLM_SCHEMA` trong `config.py`

---

## Query Translation & Routing

```
Query: "derive Laplace transform of e^at"
  │
  ├─ QueryRouter → intent=formula, filter=FORMULA, strategy=formula_first
  │
  ├─ QueryTranslator.translate()
  │    ├─ original: "derive Laplace transform of e^at"
  │    ├─ step-back: "method for Laplace transform"
  │    ├─ formula variant: "mathematical derivation of ..."
  │    └─ HyDE: "The Laplace transform of e^at is L{e^at} = 1/(s-a)..."
  │
  ├─ Embed × 4 queries → retrieve top-8 mỗi query (filter FORMULA)
  │
  ├─ RRF fusion: score(d) = Σ 1/(60 + rank_i(d))
  │
  └─ CRAG: best_score < 0.45 → augment + retry (max 2 lần)
```

---

## Configuration

Chỉnh trong `config.py` hoặc override qua `GRAGConfig`:

```python
from grag.config import GRAGConfig
from pathlib import Path

cfg = GRAGConfig(
    colbert_model     = "colbert-ir/colbertv2.0",
    llm_model         = "gemma4:e4b",
    chunk_max_words   = 200,
    chunk_overlap     = 30,
    top_k_retrieve    = 8,
    top_k_final       = 4,
    multi_query_n     = 3,
    rrf_k             = 60,
    hyde_enabled      = True,
    crag_threshold    = 0.45,
    crag_max_retries  = 2,
)

from grag.pipeline import GRAG
g = GRAG(config=cfg)
```

---

## Tích hợp làm Tool cho LLM khác

```python
# Lấy schema
schema = GRAG.get_tool_schema()

# Truyền vào OpenAI/Anthropic tools list
tools = [schema]

# Khi LLM gọi tool "grag_retrieve_and_answer":
def handle_tool_call(name, args):
    if name == "grag_retrieve_and_answer":
        return g.run(mode=args.get("mode","rag_llm"), query=args["query"])
```

---

## Tests

```bash
PYTHONPATH=. python grag/test_grag.py
# 17/17 tests pass ✅
```

---

## Tốc độ (ước tính)

| Operation | Thời gian |
|-----------|-----------|
| Indexing 10-page PDF (text layer) | ~2-5s |
| Indexing 10-page PDF (scan, PaddleOCR) | ~15-30s |
| raw_rag query | ~50-200ms |
| rag_llm query (local Gemma4) | ~2-8s |

*Đo trên CPU. GPU (CUDA) nhanh hơn 3-5x cho encoding.*
