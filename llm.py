"""
GRAG LLM Interface — Ollama / Gemma4:e4b
=========================================
Modules:
  LLMClient       — HTTP client cho Ollama (generate, stream, ping)
  LabeledChunk    — Data class: concept + keywords + summary + extra → tokenizer_input
  LabelSummarizer — Gemma4 tóm tắt TEXT / FORMULA / TABLE → input cho ColBERT tokenizer

Pipeline TABLE (chi tiết):
  Raw OCR table text
      │
      ▼
  LabelSummarizer._summarize_table_llm()   (4 LLM calls)
      ├─ [1] topic        : "So sánh accuracy của các mô hình NLP"
      ├─ [2] col_headers  : "Model, Accuracy, F1, Params"
      ├─ [3] row_highlights: "BERT đạt 0.92 cao nhất, GPT-2 thấp hơn"
      └─ [4] value_range  : "range 0.88–0.95"
      │
      ▼
  LabeledChunk.tokenizer_input =
      "So sánh accuracy mô hình NLP | Model, Accuracy, F1, Params |
       BERT đạt 0.92 cao nhất | range 0.88–0.95"
      │
      ▼
  ColBERTTokenizer.tokenize_doc(tokenizer_input)  →  [D] <tokens>
      │
      ▼  mean pooling + L2 norm
  ChromaDB vector (dim=128)

Tại sao TABLE cần 4 calls (không phải 1 tổng hợp):
  - Query "model nào F1 cao nhất?"   → match highlights
  - Query "bảng so sánh accuracy"    → match topic
  - Query "learning rate 1e-3"       → match value_range
  - Query "cột Params"               → match headers
  1 call tổng hợp thường bỏ sót ≥1 dimension → recall thấp
"""
from __future__ import annotations

import json
import logging
import urllib.request
import urllib.error
from typing import Iterator

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# RAG / HyDE / CRAG prompts
# ──────────────────────────────────────────────────────────────

RAG_PROMPT = """You are a precise technical assistant. Use ONLY the provided context to answer.
If the answer is not in the context, say "Không tìm thấy trong tài liệu."

Context:
{context}

Question: {query}

Answer (be concise and accurate):"""

HYDE_PROMPT = """Write a short technical paragraph (2-3 sentences) that directly answers:
"{query}"
Be factual and concise. No preamble."""

CRAG_EVAL_PROMPT = """Rate the relevance of these document chunks to the query on a scale 0.0-1.0.
Query: {query}
Chunks: {chunks_preview}
Return ONLY a number like 0.75"""

MULTI_QUERY_PROMPT = """Generate {n} different search queries to find information about:
"{query}"
Return one query per line, no numbering."""


# ──────────────────────────────────────────────────────────────
# Label Summarization prompts — TEXT
# ──────────────────────────────────────────────────────────────

LABEL_TEXT_SUMMARY = """Summarize the following technical text into 1-2 dense sentences.
Keep all key concepts, named entities, and technical terms. Remove filler words.
Output ONLY the summary, no preamble.

Text:
{text}

Summary:"""

LABEL_TEXT_KEYWORDS = """Extract 5-8 search keywords from this text.
Include: technical terms, named entities, domain concepts. Exclude stop words.
Output ONLY a comma-separated list, no preamble.

Text:
{text}

Keywords:"""

LABEL_TEXT_CONCEPT = """Identify the main technical concept of this text in 3-6 words.
Example outputs: "attention mechanism transformer", "gradient descent optimization"
Output ONLY the concept phrase, no preamble.

Text:
{text}

Concept:"""


# ──────────────────────────────────────────────────────────────
# Label Summarization prompts — FORMULA
# ──────────────────────────────────────────────────────────────

LABEL_FORMULA_SUMMARY = """You are given a mathematical formula or equation.
Describe in ONE concise sentence: what the formula computes, what each variable means,
and what domain it belongs to (ML, signal processing, statistics, calculus, etc.).
Output ONLY the description, no preamble.

Formula:
{text}

Description:"""

LABEL_FORMULA_KEYWORDS = """List 5-8 mathematical keywords for this formula.
Include: operation names, variable roles, domain terms. No stop words.
Output ONLY a comma-separated list, no preamble.

Formula:
{text}

Keywords:"""

LABEL_FORMULA_CONCEPT = """Name the mathematical concept or theorem this formula represents in 3-6 words.
Example outputs: "softmax attention score", "RRF reciprocal rank fusion", "cross entropy loss"
Output ONLY the concept phrase, no preamble.

Formula:
{text}

Concept:"""


# ──────────────────────────────────────────────────────────────
# Label Summarization prompts — TABLE (4 dimensions)
# ──────────────────────────────────────────────────────────────

LABEL_TABLE_TOPIC = """Read this table and state its topic in ONE short sentence.
What is being compared, measured, or listed? Include the domain if clear.
Output ONLY the topic sentence, no preamble.

Table:
{text}

Topic:"""

LABEL_TABLE_HEADERS = """List the column headers (or row headers if transposed) of this table.
If headers are implicit, infer them from the data context.
Output ONLY a comma-separated list of header names, no preamble.

Table:
{text}

Headers:"""

LABEL_TABLE_HIGHLIGHTS = """Identify the 2-3 most notable data points or rows in this table.
Focus on: extreme values, best/worst results, comparisons, outliers, trends.
Output ONLY 1-2 sentences describing these highlights, no preamble.

Table:
{text}

Highlights:"""

LABEL_TABLE_VALUE_RANGE = """Describe the range or scale of values in this table.
Include: units, approximate min/max, typical values.
If no numeric data, describe the categories briefly.
Output ONLY 1 short sentence, no preamble.

Table:
{text}

Value range:"""

LABEL_TABLE_EXPLANATION = """Explain this table in a short factual paragraph.
Include what the table is about, the important columns, the main highlights,
and the overall value range or categories when present.
Output ONLY the explanation text, no preamble.

Table:
{text}

Explanation:"""


# ──────────────────────────────────────────────────────────────
# LabeledChunk
# ──────────────────────────────────────────────────────────────

class LabeledChunk:
    """
    Chunk đã được Gemma4 xử lý — input cho ColBERT tokenizer.

    TEXT / FORMULA (3 fields):
      tokenizer_input = "<concept> | <keywords> | <summary>"

    TABLE (4 fields):
      tokenizer_input = "<topic> | <headers> | <highlights> | <value_range>"

    Field mapping:
      concept  ← concept (TEXT/FORMULA) / topic (TABLE)
      keywords ← keywords (TEXT/FORMULA) / col_headers (TABLE)
      summary  ← summary (TEXT/FORMULA) / row_highlights (TABLE)
      extra    ← "" (TEXT/FORMULA)      / value_range (TABLE)

    Ví dụ TABLE:
      raw:  "Model | Acc  | F1
             BERT  | 0.92 | 0.91
             GPT-2 | 0.89 | 0.88"

      tokenizer_input:
        "NLP model accuracy comparison | Model, Accuracy, F1 |
         BERT highest accuracy 0.92 outperforms GPT-2 0.89 | range 0.88-0.92"
    """

    __slots__ = (
        "original_text", "region_type",
        "concept", "keywords", "summary", "extra",
        "tokenizer_input", "storage_text", "page", "latex",
    )

    def __init__(
        self,
        original_text: str,
        region_type:   str,
        concept:       str,
        keywords:      str,
        summary:       str,
        extra:         str = "",
        storage_text:  str | None = None,
        page:          int = 0,
        latex:         str = "",
    ):
        self.original_text = original_text
        self.region_type   = region_type
        self.concept       = concept
        self.keywords      = keywords
        self.summary       = summary
        self.extra         = extra
        self.page          = page
        self.latex         = latex

        parts = [p.strip() for p in [concept, keywords, summary, extra] if p.strip()]
        self.tokenizer_input = " | ".join(parts)
        self.storage_text = (storage_text or original_text or self.tokenizer_input).strip()

    def to_dict(self) -> dict:
        return {
            "original_text":   self.original_text,
            "region_type":     self.region_type,
            "concept":         self.concept,
            "keywords":        self.keywords,
            "summary":         self.summary,
            "extra":           self.extra,
            "tokenizer_input": self.tokenizer_input,
            "storage_text":    self.storage_text,
            "page":            self.page,
            "latex":           self.latex,
        }

    def __repr__(self) -> str:
        return (
            f"LabeledChunk(region={self.region_type!r}, "
            f"concept={self.concept!r}, "
            f"tok_len={len(self.tokenizer_input)})"
        )


# ──────────────────────────────────────────────────────────────
# LabelSummarizer
# ──────────────────────────────────────────────────────────────

class LabelSummarizer:
    """
    Gemma4 tóm tắt từng chunk theo region type → LabeledChunk → ColBERT tokenizer.

    ┌──────────────┬──────────────────────────────────────────────────────────┐
    │ Region       │ LLM calls & output                                       │
    ├──────────────┼──────────────────────────────────────────────────────────┤
    │ TEXT         │ summary (1-2 câu) | keywords (5-8) | concept (3-6 w)    │
    │ FORMULA      │ description (1 câu) | math keywords | concept            │
    │ TABLE        │ topic | col_headers | row_highlights | value_range       │
    └──────────────┴──────────────────────────────────────────────────────────┘

    TABLE dùng 4 LLM calls vì bảng có 4 trục truy vấn độc lập:
      topic       → "bảng này về cái gì?" (match chủ đề)
      headers     → "cột nào?" (match metric, field name)
      highlights  → "hàng nào nổi bật?" (match giá trị, kết quả)
      value_range → "range bao nhiêu?" (match ngưỡng, scale, đơn vị)

    Fallback heuristic tự động khi:
      - Ollama không chạy
      - Chunk quá ngắn (< MIN_WORDS)
      - LLM trả về chuỗi rỗng
    """

    MIN_WORDS = 15
    MAX_CHARS  = 2000

    def __init__(self, llm_client: "LLMClient"):
        self.llm    = llm_client
        self._cache: dict[str, LabeledChunk] = {}

    # ── Public API ─────────────────────────────────────────────

    def label_chunk(
        self,
        text:        str,
        region_type: str = "TEXT",
        page:        int = 0,
        latex:       str = "",
    ) -> LabeledChunk:
        """1 chunk → LabeledChunk. Cache md5(text+region_type)."""
        import hashlib
        key = hashlib.md5((text + region_type).encode()).hexdigest()
        if key in self._cache:
            return self._cache[key]
        result = self._dispatch(text, region_type, page, latex)
        self._cache[key] = result
        return result

    def label_batch(
        self,
        chunks:       list[str],
        region_types: list[str] | None = None,
        pages:        list[int]  | None = None,
        latexes:      list[str]  | None = None,
    ) -> list[LabeledChunk]:
        """Batch — trả về cùng thứ tự input."""
        n            = len(chunks)
        region_types = region_types or ["TEXT"] * n
        pages        = pages        or [0]      * n
        latexes      = latexes      or [""]     * n
        out = []
        for i, (t, r, p, l) in enumerate(zip(chunks, region_types, pages, latexes)):
            logger.debug(f"LabelSummarizer [{r}] {i+1}/{n}")
            out.append(self.label_chunk(t, r, p, l))
        return out

    def get_tokenizer_inputs(self, labeled: list[LabeledChunk]) -> list[str]:
        """Trả về list tokenizer_input — input trực tiếp cho ColBERTTokenizer."""
        return [lc.tokenizer_input for lc in labeled]

    def cache_size(self) -> int:
        return len(self._cache)

    def clear_cache(self):
        self._cache.clear()

    # ── Dispatch ───────────────────────────────────────────────

    def _dispatch(self, text: str, region_type: str, page: int, latex: str) -> LabeledChunk:
        use_llm = self.llm.is_available() and (
            region_type == "TABLE" or len(text.split()) >= self.MIN_WORDS
        )
        if region_type == "TABLE":
            return (self._table_llm(text, page)
                    if use_llm else self._table_heuristic(text, page))
        elif region_type == "FORMULA":
            inp = (latex if latex.strip() else text)[:self.MAX_CHARS]
            return (self._formula_llm(text, inp, page, latex)
                    if use_llm else self._text_heuristic(text, "FORMULA", page, latex))
        else:
            return (self._text_llm(text, page, latex)
                    if use_llm else self._text_heuristic(text, "TEXT", page, latex))

    # ── TEXT ───────────────────────────────────────────────────

    def _text_llm(self, text: str, page: int, latex: str) -> LabeledChunk:
        inp = text[:self.MAX_CHARS]
        try:
            summary  = self.llm.generate(LABEL_TEXT_SUMMARY.format(text=inp))
            keywords = self.llm.generate(LABEL_TEXT_KEYWORDS.format(text=inp))
            concept  = self.llm.generate(LABEL_TEXT_CONCEPT.format(text=inp))
            if not summary.strip():
                raise ValueError("empty")
        except Exception as e:
            logger.warning(f"TEXT LLM p{page}: {e} → heuristic")
            return self._text_heuristic(text, "TEXT", page, latex)
        return LabeledChunk(original_text=text, region_type="TEXT",
                            concept=concept.strip(), keywords=keywords.strip(),
                            summary=summary.strip(), page=page, latex=latex)

    # ── FORMULA ────────────────────────────────────────────────

    def _formula_llm(self, text: str, llm_inp: str, page: int, latex: str) -> LabeledChunk:
        try:
            summary  = self.llm.generate(LABEL_FORMULA_SUMMARY.format(text=llm_inp))
            keywords = self.llm.generate(LABEL_FORMULA_KEYWORDS.format(text=llm_inp))
            concept  = self.llm.generate(LABEL_FORMULA_CONCEPT.format(text=llm_inp))
            if not summary.strip():
                raise ValueError("empty")
        except Exception as e:
            logger.warning(f"FORMULA LLM p{page}: {e} → heuristic")
            return self._text_heuristic(text, "FORMULA", page, latex)
        return LabeledChunk(original_text=text, region_type="FORMULA",
                            concept=concept.strip(), keywords=keywords.strip(),
                            summary=summary.strip(), page=page, latex=latex)

    # ── TABLE — 4 LLM calls ────────────────────────────────────

    def _table_llm(self, text: str, page: int) -> LabeledChunk:
        """
        5 LLM calls độc lập:
          call 1 → topic        (chủ đề bảng)
          call 2 → headers      (tên cột)
          call 3 → highlights   (hàng nổi bật)
          call 4 → value_range  (range số liệu)
          call 5 → explanation  (đoạn text để lưu/retrieve)

        Mỗi call tập trung 1 dimension → ColBERT tokenizer nhận
        signal rõ ràng hơn cho cả 4 loại query về bảng.
        """
        inp = text[:self.MAX_CHARS]
        try:
            topic       = self.llm.generate(LABEL_TABLE_TOPIC.format(text=inp))
            headers     = self.llm.generate(LABEL_TABLE_HEADERS.format(text=inp))
            highlights  = self.llm.generate(LABEL_TABLE_HIGHLIGHTS.format(text=inp))
            value_range = self.llm.generate(LABEL_TABLE_VALUE_RANGE.format(text=inp))
            explanation = self.llm.generate(LABEL_TABLE_EXPLANATION.format(text=inp))
            if not topic.strip():
                raise ValueError("empty topic")
        except Exception as e:
            logger.warning(f"TABLE LLM p{page}: {e} → heuristic")
            return self._table_heuristic(text, page)

        def _clean(s: str) -> str:
            return s.replace("|", ",").replace("  ", " ").strip()

        topic = _clean(topic)
        headers = _clean(headers)
        highlights = _clean(highlights)
        value_range = _clean(value_range)
        explanation = _clean(explanation)
        if not explanation:
            explanation = self._compose_table_storage_text(
                topic=topic,
                headers=headers,
                highlights=highlights,
                value_range=value_range,
            )

        return LabeledChunk(
            original_text=text, region_type="TABLE",
            concept=topic,
            keywords=headers,
            summary=highlights,
            extra=value_range,
            storage_text=explanation,
            page=page,
        )

    def _table_heuristic(self, text: str, page: int) -> LabeledChunk:
        """
        Fallback TABLE — phân tích cấu trúc bằng regex.
        topic:       dòng tiêu đề hoặc top content words
        headers:     dòng đầu có pipes/tabs
        highlights:  hàng chứa giá trị số lớn nhất
        value_range: min–max của tất cả số trong bảng
        """
        import re
        from collections import Counter

        lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]

        # ── topic ──────────────────────────────────────────────
        STOP = {"with","from","this","that","table","data","value","values",
                "show","shows","each","over","than","more","less","have","been",
                "the","and","for","are","was","its","per","not","but","also"}
        if lines and "|" not in lines[0] and "\t" not in lines[0]:
            topic      = lines[0][:120]
            data_lines = lines[1:]
        else:
            words = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
            freq  = Counter(w for w in words if w not in STOP)
            topic = "table " + " ".join(w for w, _ in freq.most_common(4))
            data_lines = lines

        # ── headers ────────────────────────────────────────────
        headers = ""
        for ln in data_lines[:3]:
            if "|" in ln or "\t" in ln:
                cells = re.split(r'[|\t]', ln)
                cells = [c.strip() for c in cells if c.strip() and not re.fullmatch(r'[-=]+', c.strip())]
                if cells and not re.match(r'^\d', cells[0]):
                    headers = ", ".join(cells[:8])
                    break
        if not headers:
            words   = re.findall(r'\b[A-Za-z]{3,}\b', text)
            headers = ", ".join(dict.fromkeys(w for w in words[:10]
                                              if w.lower() not in STOP)[:6])

        # ── highlights — hàng có max numeric value ─────────────
        max_val, best_row = float('-inf'), ""
        for ln in data_lines:
            # Chỉ lấy số dương thực sự (không phải dấu trừ của separator)
            nums = [float(x) for x in re.findall(r'(?<!\-)\b\d+\.?\d*\b', ln)]
            if nums and max(nums) > max_val:
                max_val  = max(nums)
                best_row = ln[:120]
        highlights = best_row if best_row else (data_lines[0][:120] if data_lines else "")

        # ── value_range — min/max số dương trong bảng ─────────
        # Dùng \b để tránh bắt dấu trừ của separator (---) làm số âm
        all_nums = [float(x) for x in re.findall(r'(?<!\-)\b\d+\.?\d*\b', text)
                    if float(x) > 0]   # loại bỏ zero/negative từ separators
        value_range = (f"range {min(all_nums):.4g}–{max(all_nums):.4g}"
                       if all_nums else "")

        # Sanitize: strip internal "|" from every field to avoid
        # corrupting the " | " separator in tokenizer_input
        def _clean(s: str) -> str:
            return s.replace("|", ",").replace("  ", " ").strip()

        topic = _clean(topic)
        headers = _clean(headers)
        highlights = _clean(highlights)
        value_range = _clean(value_range)

        return LabeledChunk(
            original_text=text, region_type="TABLE",
            concept=topic,
            keywords=headers,
            summary=highlights,
            extra=value_range,
            storage_text=self._compose_table_storage_text(
                topic=topic,
                headers=headers,
                highlights=highlights,
                value_range=value_range,
            ),
            page=page,
        )

    # ── TEXT/FORMULA heuristic ────────────────────────────────

    @staticmethod
    def _compose_table_storage_text(
        topic: str,
        headers: str,
        highlights: str,
        value_range: str,
    ) -> str:
        parts = []
        if topic:
            parts.append(f"Table topic: {topic}.")
        if headers:
            parts.append(f"Columns: {headers}.")
        if highlights:
            parts.append(f"Key findings: {highlights}.")
        if value_range:
            parts.append(f"Value range: {value_range}.")
        return " ".join(parts).strip()

    @staticmethod
    def _text_heuristic(
        text: str, region_type: str, page: int, latex: str
    ) -> LabeledChunk:
        import re
        from collections import Counter
        STOP = {
            "the","a","an","is","are","was","were","be","been","being",
            "in","on","at","to","for","of","and","or","with","by","from",
            "this","that","these","those","it","its","we","our","their",
            "have","has","had","do","does","did","will","would","can","could",
            "not","but","as","if","so","than","then","when","where","which",
            "what","who","how","why","also","more","such","may","into","over",
        }
        sents    = re.split(r'(?<=[.!?])\s+', text.strip())
        summary  = sents[0][:250] if sents else text[:250]
        words    = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
        freq     = Counter(w for w in words if w not in STOP)
        keywords = ", ".join(w for w, _ in freq.most_common(6))
        top3     = [w for w, _ in freq.most_common(3)]
        concept  = f"{region_type.lower()} {' '.join(top3)}"
        return LabeledChunk(original_text=text, region_type=region_type,
                            concept=concept, keywords=keywords,
                            summary=summary, page=page, latex=latex)


# ──────────────────────────────────────────────────────────────
# LLM Client
# ──────────────────────────────────────────────────────────────

class LLMClient:
    """HTTP client cho Ollama. Swap-friendly với OpenAI/Anthropic."""

    def __init__(
        self,
        base_url:    str   = "http://localhost:11434/api/generate",
        model:       str   = "gemma4:e4b",
        temperature: float = 0.1,
        max_tokens:  int   = 1024,
        timeout:     int   = 60,
    ):
        self.base_url    = base_url
        self.model       = model
        self.temperature = temperature
        self.max_tokens  = max_tokens
        self.timeout     = timeout
        self._available: bool | None = None

    def generate(self, prompt: str) -> str:
        payload = {
            "model":   self.model,
            "prompt":  prompt,
            "stream":  False,
            "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
        }
        data = json.dumps(payload).encode("utf-8")
        req  = urllib.request.Request(
            self.base_url, data=data,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read()).get("response", "").strip()
        except urllib.error.URLError as e:
            logger.error(f"LLM request thất bại: {e}"); return ""
        except Exception as e:
            logger.error(f"LLM parse lỗi: {e}"); return ""

    def generate_stream(self, prompt: str) -> Iterator[str]:
        payload = {
            "model":   self.model, "prompt": prompt, "stream": True,
            "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
        }
        data = json.dumps(payload).encode("utf-8")
        req  = urllib.request.Request(
            self.base_url, data=data,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                for line in resp:
                    line = line.decode("utf-8").strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        if tok := obj.get("response", ""):
                            yield tok
                        if obj.get("done"):
                            break
                    except json.JSONDecodeError:
                        continue
        except Exception as e:
            logger.error(f"LLM stream lỗi: {e}")

    def is_available(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            url = self.base_url.replace("/api/generate", "/api/tags")
            with urllib.request.urlopen(url, timeout=3):
                self._available = True
        except Exception:
            self._available = False
        return self._available

    def rag_answer(self, query: str, chunks: list[dict]) -> str:
        return self.generate(RAG_PROMPT.format(
            context=self._fmt_ctx(chunks), query=query))

    def rag_answer_stream(self, query: str, chunks: list[dict]) -> Iterator[str]:
        return self.generate_stream(RAG_PROMPT.format(
            context=self._fmt_ctx(chunks), query=query))

    def hyde_generate(self, query: str) -> str:
        return self.generate(HYDE_PROMPT.format(query=query))

    def evaluate_relevance(self, query: str, chunks: list[dict]) -> float:
        import re
        preview = "\n".join(c.get("text", "")[:200] for c in chunks[:3])
        raw = self.generate(CRAG_EVAL_PROMPT.format(
            query=query, chunks_preview=preview))
        m = re.search(r'[\d.]+', raw)
        return float(m.group()) if m else 0.5

    def callable_fn(self):
        def _fn(p: str) -> str: return self.generate(p)
        return _fn

    def make_summarizer(self) -> LabelSummarizer:
        """Tạo LabelSummarizer gắn với client này."""
        return LabelSummarizer(self)

    @staticmethod
    def _fmt_ctx(chunks: list[dict]) -> str:
        parts = []
        for i, c in enumerate(chunks, 1):
            text = c.get("text", "")
            meta = c.get("metadata", {})
            src  = f"[{meta.get('file_name','?')} p.{meta.get('page',0)}]"
            if meta.get("region_type") == "FORMULA" and meta.get("latex"):
                text = meta["latex"]
            parts.append(f"[{i}] {src} {text}")
        return "\n\n".join(parts)
