"""
GRAG — Grounded Retrieval-Augmented Generation
===============================================
3 chế độ chạy:

  indexing  — Đọc PDF → OCR → Chunk → Embed → Lưu ChromaDB + Manifest
  raw_rag   — Query → Retrieve → Trả về chunks (không qua LLM)
  rag_llm   — Query → Retrieve → LLM synthesis → JSON schema (tool calling)

Usage:
    from grag.pipeline import GRAG

    g = GRAG()

    # Indexing
    g.run(mode="indexing", pdf_path="paper.pdf")

    # Raw retrieval
    result = g.run(mode="raw_rag", query="What is attention mechanism?")

    # Full RAG with JSON output
    result = g.run(mode="rag_llm", query="Derive Laplace transform")
    print(result["answer"])
"""
from __future__ import annotations

import json
import hashlib
import logging
import time
from pathlib import Path
from typing import Literal

logger = logging.getLogger(__name__)

Mode = Literal["indexing", "raw_rag", "rag_llm"]


class GRAG:
    """
    GRAG Pipeline — orchestrates all components.

    Lazy-load tất cả heavy components (OCR, encoder, vector store)
    để khởi động nhanh.
    """

    def __init__(self, config=None):
        from grag.config import GRAGConfig
        self.cfg = config or GRAGConfig()

        # Lazy-initialized components
        self._ocr_engine  = None
        self._encoder     = None
        self._vector_store = None
        self._manifest    = None
        self._llm         = None
        self._adaptive    = None
        self._summarizer  = None
        self._doc_store   = None
        self._summarizer  = None

    # ══════════════════════════════════════════════════════════
    # PUBLIC API
    # ══════════════════════════════════════════════════════════

    def run(
        self,
        mode: Mode,
        *,
        # indexing args
        pdf_path:  str | Path | None = None,
        text:      str | None = None,
        file_name: str = "input.txt",
        force_reindex: bool = False,
        # query args
        query:     str | None = None,
        stream:    bool = False,
    ) -> dict:
        """
        Unified entry point.

        Returns:
          indexing → {"status": "ok", "chunks_indexed": N, "file_id": ...}
          raw_rag  → {"chunks": [...], "query_plan": {...}, "elapsed_ms": N}
          rag_llm  → JSON schema (xem config.RAG_LLM_SCHEMA)
        """
        t0 = time.perf_counter()

        if mode == "indexing":
            if pdf_path:
                result = self._run_indexing_pdf(Path(pdf_path), force_reindex)
            elif text:
                result = self._run_indexing_text(text, file_name, force_reindex)
            else:
                raise ValueError("indexing mode cần pdf_path hoặc text")
        elif mode == "raw_rag":
            if not query:
                raise ValueError("raw_rag mode cần query")
            result = self._run_raw_rag(query)
        elif mode == "rag_llm":
            if not query:
                raise ValueError("rag_llm mode cần query")
            result = self._run_rag_llm(query, stream=stream)
        else:
            raise ValueError(f"Mode không hợp lệ: {mode}. Chọn: indexing | raw_rag | rag_llm")

        elapsed = int((time.perf_counter() - t0) * 1000)
        result["elapsed_ms"] = elapsed
        logger.info(f"[{mode}] hoàn thành trong {elapsed}ms")
        return result

    # ══════════════════════════════════════════════════════════
    # MODE: INDEXING
    # ══════════════════════════════════════════════════════════

    def _run_indexing_pdf(self, pdf_path: Path, force: bool) -> dict:
        file_id = self._file_id(pdf_path)
        manifest = self._get_manifest()

        if not force and manifest.is_indexed(file_id):
            logger.info(f"File đã được index: {pdf_path.name}")
            return {
                "status": "skipped",
                "file_id": file_id,
                "chunks_indexed": 0,
                "message": "File đã được index. Dùng force_reindex=True để reindex.",
            }

        # OCR
        logger.info(f"OCR: {pdf_path.name}")
        ocr = self._get_ocr()
        blocks = ocr.process_pdf(pdf_path)

        return self._index_blocks(blocks, file_id, pdf_path.name)

    def _run_indexing_text(self, text: str, file_name: str, force: bool) -> dict:
        from grag.ocr import process_plain_text
        file_id = hashlib.sha256(text.encode()).hexdigest()[:16]
        manifest = self._get_manifest()

        if not force and manifest.is_indexed(file_id):
            return {
                "status": "skipped",
                "file_id": file_id,
                "chunks_indexed": 0,
            }

        blocks = process_plain_text(text, file_name)
        return self._index_blocks(blocks, file_id, file_name)

    def _index_blocks(self, blocks, file_id: str, file_name: str) -> dict:
        """
        Chunk → LabelSummarizer (Gemma4) → ColBERT Encode → ChromaDB.

        Flow:
          raw_chunk
              │
              ▼  LabelSummarizer.label_batch()  ← Gemma4 nếu available
              │  TEXT:    concept | keywords | summary
              │  FORMULA: concept | math_kw  | description
              │  TABLE:   topic   | headers  | highlights | value_range
              ▼
          tokenizer_input  ← input cho ColBERTTokenizer (dense, ít noise)
              │
              ▼  ColBERTEncoder.encode_batch()
              ▼
          ChromaDB vector (dim=128)
        """
        from grag.colbert import ColBERTTokenizer
        encoder    = self._get_encoder()
        vs         = self._get_vector_store()
        summarizer = self._get_summarizer()

        raw_chunks:  list[str]  = []
        raw_rtypes:  list[str]  = []
        raw_pages:   list[int]  = []
        raw_latexes: list[str]  = []
        base_metas:  list[dict] = []
        chunk_idx = 0

        for block in blocks:
            if block.region_type in {"FORMULA", "TABLE"}:
                word_chunks = [block.text]
            else:
                word_chunks = ColBERTTokenizer.chunk_words(
                    block.text,
                    max_words=self.cfg.chunk_max_words,
                    overlap=self.cfg.chunk_overlap,
                )
            for c in word_chunks:
                if not c.strip():
                    continue
                raw_chunks.append(c)
                raw_rtypes.append(block.region_type)
                raw_pages.append(block.page)
                raw_latexes.append(block.latex if block.region_type == "FORMULA" else "")
                base_metas.append({
                    "file_id":     file_id,
                    "file_name":   file_name,
                    "page":        block.page,
                    "region_type": block.region_type,
                    "chunk_index": chunk_idx,
                    "latex":       block.latex if block.region_type == "FORMULA" else "",
                    "confidence":  block.confidence,
                })
                chunk_idx += 1

        if not raw_chunks:
            return {
                "status":         "ok",
                "file_id":        file_id,
                "chunks_indexed": 0,
                "warning":        "Không có text nào được extract",
            }

        # ── LabelSummarizer: Gemma4 tóm tắt → tokenizer_input ──────
        llm_mode = "Gemma4" if summarizer.llm.is_available() else "heuristic"
        logger.info(f"LabelSummarizer ({llm_mode}): {len(raw_chunks)} chunks...")

        labeled    = summarizer.label_batch(
            chunks=raw_chunks,
            region_types=raw_rtypes,
            pages=raw_pages,
            latexes=raw_latexes,
        )
        tok_inputs = summarizer.get_tokenizer_inputs(labeled)
        stored_chunks = []

        # Gắn label metadata vào mỗi chunk
        metadatas = []
        for raw_chunk, meta, lc in zip(raw_chunks, base_metas, labeled):
            meta["tokenizer_input"] = lc.tokenizer_input[:500]
            meta["concept"]         = lc.concept[:200]
            meta["llm_labeled"]     = summarizer.llm.is_available()
            if lc.region_type == "TABLE":
                stored_text = lc.storage_text or lc.tokenizer_input or raw_chunk
                meta["text_source"] = "llm_table_explanation"
                meta["table_ocr_text"] = raw_chunk[:2000]
                meta["table_explained_text"] = stored_text[:2000]
            else:
                stored_text = raw_chunk
                meta["text_source"] = "ocr_raw"
            # TABLE-specific fields — lưu riêng để query/filter dễ hơn
            if lc.region_type == "TABLE":
                meta["tbl_topic"]      = lc.concept[:200]     # topic bảng
                meta["tbl_headers"]    = lc.keywords[:300]    # tên cột
                meta["tbl_highlights"] = lc.summary[:300]     # hàng nổi bật
                meta["tbl_range"]      = lc.extra[:100]       # range giá trị
            stored_chunks.append(stored_text)
            metadatas.append(meta)

        # ── ColBERT encode tokenizer_inputs (không phải raw text) ───
        logger.info(f"Encoding {len(tok_inputs)} labeled chunks...")
        BATCH = 32
        embeddings = []
        for i in range(0, len(tok_inputs), BATCH):
            batch = tok_inputs[i: i + BATCH]
            embeddings.extend(encoder.encode_batch(batch, is_query=False))

        # ── Lưu vào ChromaDB ────────────────────────────────────────
        # document = text lưu cho retrieve; TABLE dùng bản giải thích từ LLM
        # embedding = encode(tokenizer_input) (label-dense, ít noise)
        # metadata  = base info + label fields (concept, summary, table fields)
        vs.delete_by_file(file_id)
        vs.add_chunks(stored_chunks, embeddings, metadatas)

        # ── Đăng ký vào PartitionGraph (DRAG) ───────────────────
        # Phân vùng document bằng tích vô hướng topic vectors tên file
        from grag.drag import extract_topics
        all_concepts = [lc.concept for lc in labeled if lc.concept.strip()][:10]
        llm_fn       = self._get_llm().callable_fn() if self._get_llm().is_available() else None
        doc_topics   = extract_topics(
            file_name + " " + " ".join(all_concepts),
            llm_fn=llm_fn,
            n=8,
        )
        doc_store    = self._get_doc_store()
        partition_id = doc_store.register_document(file_id, file_name, doc_topics)

        self._get_manifest().register(file_id, {
            "file_id":      file_id,
            "file_name":    file_name,
            "n_chunks":     len(raw_chunks),
            "n_blocks":     len(blocks),
            "llm_labeled":  summarizer.llm.is_available(),
            "partition_id": partition_id,
            "topics":       json.dumps(doc_topics),
        })

        logger.info(
            f"Indexed {len(raw_chunks)} chunks từ '{file_name}' "
            f"→ partition {partition_id}"
        )
        return {
            "status":         "ok",
            "file_id":        file_id,
            "file_name":      file_name,
            "chunks_indexed": len(raw_chunks),
            "blocks_found":   len(blocks),
            "llm_labeled":    summarizer.llm.is_available(),
            "partition_id":   partition_id,
            "topics":         doc_topics,
        }

    # ══════════════════════════════════════════════════════════
    # MODE: RAW_RAG
    # ══════════════════════════════════════════════════════════

    def _run_raw_rag(self, query: str) -> dict:
        """
        Retrieve dùng TARW (Topic-Aware Random Walk) nếu có partitions,
        fallback về AdaptiveRAG nếu chưa có documents.
        """
        from grag.drag import extract_topics
        adaptive  = self._get_adaptive()
        llm       = self._get_llm()
        llm_fn    = llm.callable_fn() if llm.is_available() else None
        doc_store = self._get_doc_store()

        # Extract query topics cho TARW routing
        query_topics = extract_topics(query, llm_fn=llm_fn, n=5)

        tarw_result = None
        if doc_store.partition_graph.partition_count() > 0:
            # ── TARW path ────────────────────────────────────────
            encoder  = self._get_encoder()
            q_emb    = encoder.encode_query(query)
            retriever = doc_store.make_tarw_retriever(self._get_vector_store())
            tarw_result = retriever.retrieve(
                query_embedding=q_emb,
                query_topics=query_topics,
                top_k=self.cfg.top_k_final,
            )
            raw_chunks = tarw_result.chunks
            tarw_stats = {
                "hops":               tarw_result.hops,
                "messages":           tarw_result.messages,
                "partitions_visited": len(tarw_result.partitions_visited),
                "hit_partition":      tarw_result.hit_partition,
            }
            logger.info(
                f"TARW: {tarw_result.hops} hops, "
                f"{tarw_result.messages} msgs, "
                f"hit={tarw_result.hit_partition}"
            )
        else:
            raw_chunks = []
            tarw_stats = {}

        # Nếu TARW không tìm được → fallback AdaptiveRAG
        if not raw_chunks:
            from grag.retrieval import RetrievedChunk
            adaptive_chunks, plan = adaptive.retrieve(query, llm_fn=llm_fn)
            raw_chunks = [
                {
                    "text":     c.text,
                    "metadata": c.metadata,
                    "score":    c.score,
                    "distance": 1.0 - c.score,
                }
                for c in adaptive_chunks
            ]
            plan_dict = {
                "original":    plan.original,
                "sub_queries": plan.sub_queries,
                "intent":      plan.intent,
                "strategy":    plan.strategy,
                "filter":      plan.filter,
            }
        else:
            plan_dict = {
                "original":    query,
                "sub_queries": [query],
                "intent":      "tarw",
                "strategy":    "tarw",
                "filter":      None,
            }

        return {
            "mode":          "raw_rag",
            "query":         query,
            "query_topics":  query_topics,
            "chunks": [
                {
                    "text":      c.get("text", ""),
                    "metadata":  c.get("metadata", {}),
                    "score":     round(float(c.get("score", 0)), 4),
                    "rrf_score": round(float(c.get("rrf_score", 0)), 6),
                    "rank":      i + 1,
                }
                for i, c in enumerate(raw_chunks)
            ],
            "query_plan":       plan_dict,
            "total_retrieved":  len(raw_chunks),
            "tarw":             tarw_stats,
            "partition_stats":  doc_store.partition_graph.stats(),
        }

    # ══════════════════════════════════════════════════════════
    # MODE: RAG_LLM
    # ══════════════════════════════════════════════════════════

    def _run_rag_llm(self, query: str, stream: bool = False) -> dict:
        """
        Full RAG pipeline → JSON schema cho tool calling.
        """
        adaptive = self._get_adaptive()
        llm      = self._get_llm()
        llm_fn   = llm.callable_fn() if llm.is_available() else None

        chunks, plan = adaptive.retrieve(query, llm_fn=llm_fn)

        # Quyết định có cần LLM không (Adaptive RAG)
        if not chunks:
            answer     = "Không tìm thấy thông tin liên quan trong tài liệu."
            confidence = 0.0
        elif llm.is_available():
            chunk_dicts = [
                {"text": c.text, "metadata": c.metadata}
                for c in chunks
            ]
            answer     = llm.rag_answer(query, chunk_dicts)
            # LLM-as-judge confidence
            confidence = llm.evaluate_relevance(query, chunk_dicts)
        else:
            # Fallback: ghép chunks trực tiếp
            answer     = "\n\n".join(c.text for c in chunks[:3])
            confidence = chunks[0].rrf_score if chunks else 0.0

        # Build JSON schema output
        best_rrf = chunks[0].rrf_score if chunks else 0.0

        result = {
            "mode":    "rag_llm",
            "answer":  answer,
            "confidence": round(float(confidence), 3),
            "sources": [
                {
                    "file":        c.metadata.get("file_name", ""),
                    "page":        int(c.metadata.get("page", 0)),
                    "region_type": c.metadata.get("region_type", "TEXT"),
                    "rrf_score":   round(c.rrf_score, 6),
                    "snippet":     c.text[:200],
                }
                for c in chunks
            ],
            "chunks_used":      len(chunks),
            "query_translated": plan.sub_queries,
            "retrieval_score":  round(best_rrf, 6),
        }

        return result

    # ══════════════════════════════════════════════════════════
    # TOOL CALLING SCHEMA
    # ══════════════════════════════════════════════════════════

    @staticmethod
    def get_tool_schema() -> dict:
        """
        Trả về JSON schema dạng OpenAI/Anthropic tool calling.
        Dùng khi tích hợp GRAG làm tool cho LLM khác.
        """
        from grag.config import RAG_LLM_SCHEMA
        return {
            "type":     "function",
            "function": {
                "name":        "grag_retrieve_and_answer",
                "description": (
                    "Retrieve relevant documents and generate a grounded answer. "
                    "Use when answering questions about indexed documents."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type":        "string",
                            "description": "Question to answer from indexed documents",
                        },
                        "mode": {
                            "type":    "string",
                            "enum":    ["raw_rag", "rag_llm"],
                            "default": "rag_llm",
                        },
                    },
                    "required": ["query"],
                },
                "returns": RAG_LLM_SCHEMA,
            },
        }

    # ══════════════════════════════════════════════════════════
    # Lazy component getters
    # ══════════════════════════════════════════════════════════

    def _get_ocr(self):
        if self._ocr_engine is None:
            from grag.ocr import GRAGOCREngine
            self._ocr_engine = GRAGOCREngine(
                lang=self.cfg.paddle_lang,
                use_gpu=self.cfg.paddle_use_gpu,
            )
        return self._ocr_engine

    def _get_encoder(self):
        if self._encoder is None:
            from grag.colbert import ColBERTEncoder
            from grag.config import COLBERT_DIM
            self._encoder = ColBERTEncoder(
                model_name=self.cfg.colbert_model,
                dim=COLBERT_DIM,
            )
        return self._encoder

    def _get_vector_store(self):
        if self._vector_store is None:
            from grag.storage import VectorStore
            from grag.config import CHROMA_COLLECTION
            self._vector_store = VectorStore(
                persist_dir=self.cfg.chroma_dir,
                collection_name=CHROMA_COLLECTION,
            )
        return self._vector_store

    def _get_manifest(self):
        if self._manifest is None:
            from grag.storage import Manifest
            self._manifest = Manifest(self.cfg.manifest_path)
        return self._manifest

    def _get_llm(self):
        if self._llm is None:
            from grag.llm import LLMClient
            self._llm = LLMClient(
                base_url=self.cfg.llm_url,
                model=self.cfg.llm_model,
            )
        return self._llm

    def _get_doc_store(self):
        if self._doc_store is None:
            from grag.storage import DocumentStore
            self._doc_store = DocumentStore(self.cfg.chroma_dir)
        return self._doc_store

    def _get_summarizer(self):
        if self._summarizer is None:
            from grag.llm import LabelSummarizer
            self._summarizer = LabelSummarizer(self._get_llm())
        return self._summarizer

    def _get_summarizer(self):
        if self._summarizer is None:
            from grag.llm import LabelSummarizer
            self._summarizer = LabelSummarizer(self._get_llm())
        return self._summarizer

    def _get_adaptive(self):
        if self._adaptive is None:
            from grag.retrieval import AdaptiveRAG
            self._adaptive = AdaptiveRAG(
                encoder=self._get_encoder(),
                vector_store=self._get_vector_store(),
                config=self.cfg,
            )
        return self._adaptive

    # ── Utils ──────────────────────────────────────────────────

    @staticmethod
    def _file_id(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
        return h.hexdigest()[:16]

    def stats(self) -> dict:
        """Thông tin hệ thống."""
        return {
            "vector_store": self._get_vector_store().stats(),
            "manifest":     self._get_manifest().all_files(),
            "llm_available": self._get_llm().is_available(),
            "config": {
                "colbert_model":  self.cfg.colbert_model,
                "llm_model":      self.cfg.llm_model,
                "chunk_max_words": self.cfg.chunk_max_words,
                "top_k_retrieve": self.cfg.top_k_retrieve,
                "top_k_final":    self.cfg.top_k_final,
            },
        }
