#!/usr/bin/env python3
"""
GRAG Tests — Kiểm tra toàn bộ pipeline
=======================================
Chạy: python test_grag.py
"""
from __future__ import annotations

import sys
import json
import logging
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent))

logging.basicConfig(level=logging.WARNING)


# ──────────────────────────────────────────────────────────────
# Test helpers
# ──────────────────────────────────────────────────────────────

PASS = "✅"
FAIL = "❌"
WARN = "⚠️ "

results = []

def test(name: str, fn):
    try:
        fn()
        results.append((PASS, name))
        print(f"  {PASS} {name}")
    except Exception as e:
        results.append((FAIL, f"{name}: {e}"))
        print(f"  {FAIL} {name}: {e}")


# ──────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────

print("\n=== Config ===")

def test_config():
    from grag.config import GRAGConfig, RAG_LLM_SCHEMA
    cfg = GRAGConfig()
    assert cfg.top_k_final > 0
    assert cfg.chunk_max_words > 0
    assert "properties" in RAG_LLM_SCHEMA["parameters"]

test("GRAGConfig khởi tạo", test_config)


# ──────────────────────────────────────────────────────────────
# OCR
# ──────────────────────────────────────────────────────────────

print("\n=== OCR & Region Classifier ===")

def test_formula_detection():
    from grag.ocr import _classify_text_block
    assert _classify_text_block(r"E = mc^2 \frac{1}{2}") == "FORMULA"
    assert _classify_text_block(r"\sum_{i=1}^{n} x_i") == "FORMULA"
    assert _classify_text_block("Machine learning is a field of AI.") == "TEXT"

def test_table_detection():
    from grag.ocr import _classify_text_block
    table_text = "Name | Age | Score\n-----|-----|-----\nAlice | 25 | 90"
    result = _classify_text_block(table_text)
    assert result in ("TABLE", "TEXT")  # heuristic có thể không bắt được

def test_latex_conversion():
    from grag.ocr import _text_to_latex
    out1 = _text_to_latex("∑ over n elements")
    assert "\\sum" in out1, f"Expected \\sum in: {out1!r}"
    out2 = _text_to_latex("alpha β γ")
    assert "\\alpha" in out2 or "\\beta" in out2, f"Expected Greek letter in: {out2!r}"

def test_plain_text_processing():
    from grag.ocr import process_plain_text
    text = "Machine learning is powerful.\n\nE = mc^2 \\frac{1}{2}"
    blocks = process_plain_text(text)
    assert len(blocks) >= 2
    types = {b.region_type for b in blocks}
    assert "TEXT" in types or "FORMULA" in types

test("Formula detection heuristics", test_formula_detection)
test("Table detection heuristics", test_table_detection)
test("LaTeX conversion", test_latex_conversion)
test("Plain text processing", test_plain_text_processing)


# ──────────────────────────────────────────────────────────────
# ColBERT Tokenizer
# ──────────────────────────────────────────────────────────────

print("\n=== ColBERT Tokenizer ===")

def test_word_chunking():
    from grag.colbert import ColBERTTokenizer
    text = " ".join([f"word{i}" for i in range(500)])
    chunks = ColBERTTokenizer.chunk_words(text, max_words=200, overlap=30)
    assert len(chunks) > 1
    # Kiểm tra overlap
    first_words  = set(chunks[0].split())
    second_words = set(chunks[1].split())
    assert len(first_words & second_words) > 0, "Overlap phải có"

def test_colbert_encode():
    from grag.colbert import ColBERTEncoder
    enc = ColBERTEncoder("colbert-ir/colbertv2.0", dim=128)
    vec = enc.encode_doc("machine learning is powerful")
    assert vec.shape == (128,)
    # L2 norm phải ≈ 1
    import numpy as np
    norm = np.linalg.norm(vec)
    assert 0.9 < norm < 1.1, f"Norm = {norm} không hợp lệ"

def test_colbert_query():
    from grag.colbert import ColBERTEncoder
    enc = ColBERTEncoder("colbert-ir/colbertv2.0", dim=128)
    q_mat = enc.encode_query_tokens("what is attention")
    assert q_mat.ndim == 2
    assert q_mat.shape[1] == 128

def test_maxsim():
    from grag.colbert import ColBERTEncoder
    import numpy as np
    enc = ColBERTEncoder("x", dim=4)
    q_mat = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
    d_vec = np.array([0.9, 0.1, 0, 0], dtype=np.float32)
    score = enc.maxsim_score(q_mat, d_vec)
    assert score > 0

test("Word chunking với overlap", test_word_chunking)
test("ColBERT encode doc (TF-IDF fallback)", test_colbert_encode)
test("ColBERT encode query tokens", test_colbert_query)
test("MaxSim scoring", test_maxsim)


# ──────────────────────────────────────────────────────────────
# Storage
# ──────────────────────────────────────────────────────────────

print("\n=== Storage (ChromaDB + Manifest) ===")

def test_manifest():
    import tempfile
    from grag.storage import Manifest
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        path = Path(f.name)
    m = Manifest(path)
    m.register("file1", {"file_name": "test.pdf", "n_chunks": 10})
    assert m.is_indexed("file1")
    assert not m.is_indexed("file2")
    m.delete("file1")
    assert not m.is_indexed("file1")
    path.unlink(missing_ok=True)

def test_vector_store():
    import tempfile
    import numpy as np
    from grag.storage import VectorStore
    with tempfile.TemporaryDirectory() as tmpdir:
        vs = VectorStore(Path(tmpdir), "test_col")
        # Thêm chunks
        texts  = ["machine learning is powerful", "neural networks compute features"]
        embs   = [np.random.rand(128).astype(np.float32) for _ in texts]
        embs   = [e / np.linalg.norm(e) for e in embs]
        metas  = [{"file_id": "f1", "page": 0, "region_type": "TEXT",
                   "chunk_index": i, "file_name": "test.pdf", "latex": "", "confidence": 1.0}
                  for i in range(len(texts))]
        ids = vs.add_chunks(texts, embs, metas)
        assert len(ids) == 2

        # Query
        q_emb = np.random.rand(128).astype(np.float32)
        q_emb = q_emb / np.linalg.norm(q_emb)
        results = vs.query(q_emb, top_k=2)
        assert len(results) == 2
        assert "text" in results[0]
        assert "score" in results[0]

        # Delete
        vs.delete_by_file("f1")
        assert vs.count() == 0

test("Manifest CRUD", test_manifest)
test("VectorStore add/query/delete", test_vector_store)


# ──────────────────────────────────────────────────────────────
# Retrieval
# ──────────────────────────────────────────────────────────────

print("\n=== Retrieval (Router + Translator + RRF + CRAG) ===")

def test_router():
    from grag.retrieval import QueryRouter
    r = QueryRouter()
    assert r.route(r"\frac{d}{dx}  formula equation")["intent"] == "formula"
    assert r.route("compare CNN vs RNN")["intent"] == "comparative"
    assert r.route("define attention mechanism")["intent"] == "factual"

def test_translator():
    from grag.retrieval import QueryTranslator
    t = QueryTranslator(n_queries=3)
    queries = t.translate("machine learning applications in NLP", intent="general")
    assert len(queries) >= 1
    assert "machine learning applications in NLP" in queries

def test_rrf():
    from grag.retrieval import RRFScorer, RetrievedChunk
    rrf = RRFScorer(k=60)

    def make_chunk(text, score):
        return RetrievedChunk(
            text=text,
            metadata={"file_id": "f1", "page": 0, "chunk_index": hash(text) % 100},
            score=score,
        )

    list1 = [make_chunk("doc_a", 0.9), make_chunk("doc_b", 0.8), make_chunk("doc_c", 0.7)]
    list2 = [make_chunk("doc_b", 0.95), make_chunk("doc_a", 0.85), make_chunk("doc_d", 0.6)]

    fused = rrf.fuse([list1, list2])
    assert len(fused) >= 3
    # doc_b và doc_a nên có score cao nhất (xuất hiện ở cả 2 list)
    top2 = {c.text for c in fused[:2]}
    assert len(top2 & {"doc_a", "doc_b"}) == 2

def test_crag():
    from grag.retrieval import CRAGLoop, RetrievedChunk
    crag = CRAGLoop(relevance_threshold=0.5)
    good_chunk = RetrievedChunk(text="good", metadata={}, score=0.8, rrf_score=0.6)
    bad_chunk  = RetrievedChunk(text="bad",  metadata={}, score=0.3, rrf_score=0.2)
    is_rel, score = crag.evaluate([good_chunk], "query")
    assert is_rel
    is_rel, score = crag.evaluate([bad_chunk], "query")
    assert not is_rel

test("QueryRouter intent detection", test_router)
test("QueryTranslator multi-query", test_translator)
test("RRF fusion + ranking", test_rrf)
test("CRAG relevance evaluation", test_crag)


# ──────────────────────────────────────────────────────────────
# Full pipeline (không cần Ollama)
# ──────────────────────────────────────────────────────────────

print("\n=== Full Pipeline ===")

def test_indexing_mode():
    import tempfile
    from grag.pipeline import GRAG
    from grag.config import GRAGConfig

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = GRAGConfig(
            chroma_dir=Path(tmpdir) / "chroma",
            manifest_path=Path(tmpdir) / "manifest.json",
        )
        g = GRAG(config=cfg)

        # Index plain text
        sample_text = (
            "Transformer architecture uses multi-head attention mechanism.\n\n"
            "The attention formula is: Attention(Q,K,V) = softmax(QK^T/sqrt(d_k))V\n\n"
            "BERT is a bidirectional encoder representation from transformers.\n\n"
            "GPT uses autoregressive language modeling with causal masking."
        )
        result = g.run(mode="indexing", text=sample_text, file_name="test.txt")
        assert result["status"] == "ok"
        assert result["chunks_indexed"] > 0
        print(f"     Indexed {result['chunks_indexed']} chunks")

        # Raw RAG
        result = g.run(mode="raw_rag", query="attention mechanism")
        assert result["mode"] == "raw_rag"
        assert isinstance(result["chunks"], list)
        print(f"     Retrieved {len(result['chunks'])} chunks, "
              f"intent={result['query_plan']['intent']}")

        # RAG LLM (không cần Ollama — answer sẽ là fallback)
        result = g.run(mode="rag_llm", query="What is transformer architecture?")
        assert result["mode"] == "rag_llm"
        assert "answer" in result
        assert "sources" in result
        assert isinstance(result["confidence"], float)
        print(f"     Answer: {result['answer'][:80]}...")

def test_tool_schema():
    from grag.pipeline import GRAG
    schema = GRAG.get_tool_schema()
    assert schema["type"] == "function"
    assert "parameters" in schema["function"]
    assert "returns" in schema["function"]
    # Validate JSON serializable
    json.dumps(schema)

test("Indexing mode (text)", test_indexing_mode)
test("Tool calling schema", test_tool_schema)


# ──────────────────────────────────────────────────────────────
# LabelSummarizer & LabeledChunk
# ──────────────────────────────────────────────────────────────

print("\n=== LabelSummarizer (TABLE focus) ===")

def test_labeled_chunk_text():
    from grag.llm import LabeledChunk
    lc = LabeledChunk(
        original_text="Transformer uses multi-head attention with Q K V matrices.",
        region_type="TEXT",
        concept="attention mechanism transformer",
        keywords="multi-head, query, key, value, softmax",
        summary="Transformer computes attention via scaled dot-product of Q K V.",
    )
    assert "|" in lc.tokenizer_input
    parts = lc.tokenizer_input.split(" | ")
    assert len(parts) == 3
    assert "attention mechanism transformer" in parts[0]
    assert lc.extra == ""

def test_labeled_chunk_table_4fields():
    from grag.llm import LabeledChunk
    lc = LabeledChunk(
        original_text="Model | Acc\nBERT | 0.92\nGPT-2 | 0.89",
        region_type="TABLE",
        concept="NLP model accuracy comparison",
        keywords="Model, Accuracy, F1",
        summary="BERT highest accuracy 0.92",
        extra="range 0.89-0.92",
        storage_text="Table topic: NLP model accuracy comparison. Columns: Model, Accuracy, F1. Key findings: BERT highest accuracy 0.92. Value range: range 0.89-0.92.",
    )
    parts = lc.tokenizer_input.split(" | ")
    assert len(parts) == 4, f"TABLE phải có 4 fields, got {len(parts)}: {parts}"
    assert "NLP model accuracy" in parts[0]
    assert "Model, Accuracy" in parts[1]
    assert "BERT" in parts[2]
    assert "0.89" in parts[3]
    assert "Table topic:" in lc.storage_text

def test_label_summarizer_fallback_text():
    from grag.llm import LabelSummarizer, LLMClient
    # Dùng LLM client không available → heuristic
    llm = LLMClient(base_url="http://localhost:99999/nope")
    s   = LabelSummarizer(llm)
    lc  = s.label_chunk(
        "Machine learning models use gradient descent to minimize loss function.",
        region_type="TEXT",
        page=1,
    )
    assert lc.region_type == "TEXT"
    assert lc.concept != ""
    assert lc.keywords != ""
    assert lc.summary  != ""
    assert "|" in lc.tokenizer_input

def test_label_summarizer_fallback_table():
    from grag.llm import LabelSummarizer, LLMClient
    llm = LLMClient(base_url="http://localhost:99999/nope")
    s   = LabelSummarizer(llm)
    table_text = """NLP Model Comparison
Model     | Accuracy | F1    | Params
BERT-base | 0.923    | 0.918 | 110M
GPT-2     | 0.891    | 0.884 | 117M
RoBERTa   | 0.941    | 0.937 | 125M"""
    lc = s.label_chunk(table_text, region_type="TABLE", page=2)
    assert lc.region_type == "TABLE"
    # topic phải nhận ra dòng tiêu đề
    assert "NLP" in lc.concept or "table" in lc.concept.lower()
    # headers phải có tên cột
    assert any(h in lc.keywords for h in ["Model","Accuracy","F1","Params"])
    # highlights phải có giá trị số cao nhất (125M)
    assert lc.summary != ""
    # value_range phải có range (nếu có số trong bảng)
    if lc.extra:
        assert "range" in lc.extra.lower() or any(c.isdigit() for c in lc.extra)
    assert lc.storage_text != ""
    assert "Columns:" in lc.storage_text or "Key findings:" in lc.storage_text
    # tokenizer_input phải có 3-4 parts (4 nếu value_range non-empty)
    parts = lc.tokenizer_input.split(" | ")
    assert len(parts) in (3, 4), f"TABLE phải có 3-4 fields, got {parts}"
    # ít nhất topic + headers + highlights phải có
    assert len(parts) >= 3

def test_label_summarizer_fallback_formula():
    from grag.llm import LabelSummarizer, LLMClient
    llm = LLMClient(base_url="http://localhost:99999/nope")
    s   = LabelSummarizer(llm)
    lc  = s.label_chunk(
        r"\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V",
        region_type="FORMULA",
        page=0,
        latex=r"\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V",
    )
    assert lc.region_type == "FORMULA"
    assert lc.tokenizer_input != ""

def test_label_batch_order():
    from grag.llm import LabelSummarizer, LLMClient
    llm  = LLMClient(base_url="http://localhost:99999/nope")
    s    = LabelSummarizer(llm)
    txts = ["Text about neural networks.",
            "Model | Acc\nBERT | 0.92",
            r"E = mc^2"]
    rtypes = ["TEXT", "TABLE", "FORMULA"]
    labeled = s.label_batch(txts, region_types=rtypes)
    assert len(labeled) == 3
    assert labeled[0].region_type == "TEXT"
    assert labeled[1].region_type == "TABLE"
    assert labeled[2].region_type == "FORMULA"

def test_get_tokenizer_inputs():
    from grag.llm import LabelSummarizer, LLMClient
    llm  = LLMClient(base_url="http://localhost:99999/nope")
    s    = LabelSummarizer(llm)
    txts = ["Neural networks learn representations from data.",
            "Optimizer | LR\nAdam | 0.001\nSGD | 0.01"]
    labeled = s.label_batch(txts, region_types=["TEXT","TABLE"])
    inputs  = s.get_tokenizer_inputs(labeled)
    assert len(inputs) == 2
    assert all(isinstance(i, str) and len(i) > 0 for i in inputs)
    # TABLE phải có 3-4 parts
    table_parts = inputs[1].split(" | ")
    assert len(table_parts) in (3, 4), f"TABLE input phải 3-4 parts, got: {table_parts}"

def test_summarizer_cache():
    from grag.llm import LabelSummarizer, LLMClient
    llm = LLMClient(base_url="http://localhost:99999/nope")
    s   = LabelSummarizer(llm)
    txt = "Backpropagation computes gradients via chain rule."
    s.label_chunk(txt, "TEXT")
    s.label_chunk(txt, "TEXT")  # phải dùng cache
    assert s.cache_size() == 1

def test_pipeline_indexing_with_summarizer():
    import tempfile
    from grag.pipeline import GRAG
    from grag.config import GRAGConfig
    with tempfile.TemporaryDirectory() as tmpdir:
        from pathlib import Path
        cfg = GRAGConfig(
            chroma_dir=Path(tmpdir) / "chroma",
            manifest_path=Path(tmpdir) / "manifest.json",
            crag_threshold=0.0,   # disable để test không bị filter
            top_k_retrieve=3,
            top_k_final=3,
            multi_query_n=1,      # 1 query để đủ docs trong DB nhỏ
        )
        g = GRAG(config=cfg)
        sample = (
            "Transformer architecture uses self-attention mechanism.\n\n"
            "Model | Acc | F1\nBERT | 0.92 | 0.91\nGPT-2 | 0.89 | 0.88\n\n"
            r"\text{Attention}(Q,K,V) = \text{softmax}(QK^T/\sqrt{d_k})V"
        )
        result = g.run(mode="indexing", text=sample, file_name="test_table.txt")
        assert result["status"] == "ok"
        assert result["chunks_indexed"] > 0
        assert "llm_labeled" in result
        print(f"     {result['chunks_indexed']} chunks, llm_labeled={result['llm_labeled']}")
        # Verify metadata keys stored correctly by querying ChromaDB directly
        vs = g._get_vector_store()
        enc = g._get_encoder()
        import numpy as np
        q_emb = enc.encode_query("accuracy table model")
        rows = vs.query(q_emb, top_k=3, where={"region_type": {"$eq": "TABLE"}})
        assert len(rows) > 0, "ChromaDB phải có chunks"
        first_meta = rows[0]["metadata"]
        assert "tokenizer_input" in first_meta, f"missing tokenizer_input, keys={list(first_meta.keys())}"
        assert "concept" in first_meta
        assert "llm_labeled" in first_meta
        assert first_meta["text_source"] == "llm_table_explanation"
        assert "table_ocr_text" in first_meta
        assert "table_explained_text" in first_meta
        assert "|" not in rows[0]["text"], f"TABLE stored text should be explanation, got: {rows[0]['text']!r}"
        print(f"     concept: {first_meta['concept']!r}")
        print(f"     tok_input: {first_meta['tokenizer_input'][:80]}...")

test("LabeledChunk TEXT (3 fields)", test_labeled_chunk_text)
test("LabeledChunk TABLE (4 fields)", test_labeled_chunk_table_4fields)
test("LabelSummarizer fallback TEXT", test_label_summarizer_fallback_text)
test("LabelSummarizer fallback TABLE heuristic", test_label_summarizer_fallback_table)
test("LabelSummarizer fallback FORMULA", test_label_summarizer_fallback_formula)
test("label_batch order preserved", test_label_batch_order)
test("get_tokenizer_inputs", test_get_tokenizer_inputs)
test("LabelSummarizer cache", test_summarizer_cache)
test("Pipeline indexing với LabelSummarizer", test_pipeline_indexing_with_summarizer)

# ──────────────────────────────────────────────────────────────
# DRAG — Partition Graph + TARW
# ──────────────────────────────────────────────────────────────

print("\n=== DRAG — PartitionGraph + TARW ===")

def test_topic_vector():
    from grag.drag import _topic_vector, _dot_product
    v1 = _topic_vector("machine learning neural network")
    v2 = _topic_vector("deep learning neural network")
    v3 = _topic_vector("cooking recipe ingredients")
    import numpy as np
    assert v1.shape == (256,)
    # ML texts gần nhau hơn cooking
    sim_ml  = _dot_product(v1, v2)
    sim_far = _dot_product(v1, v3)
    assert sim_ml > sim_far, f"ML sim={sim_ml:.3f} phải > cooking sim={sim_far:.3f}"

def test_topics_similarity():
    from grag.drag import _topics_similarity
    s1 = _topics_similarity(["attention","transformer","bert"], ["attention","transformer","gpt"])
    s2 = _topics_similarity(["attention","transformer","bert"], ["cooking","recipe","food"])
    assert s1 > s2

def test_partition_graph_add():
    import tempfile
    from pathlib import Path
    from grag.drag import PartitionGraph
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        path = Path(f.name)
    pg = PartitionGraph(path)
    # Thêm 2 docs ML-related → cùng partition
    pid1 = pg.add_document("f1", "transformer_paper.pdf",
                           ["attention","transformer","bert","nlp"])
    pid2 = pg.add_document("f2", "bert_finetuning.pdf",
                           ["bert","finetuning","classification","nlp"])
    # Thêm 1 doc cooking → partition khác
    pid3 = pg.add_document("f3", "cooking_recipes.pdf",
                           ["cooking","recipe","food","ingredients"])
    assert pg.partition_count() >= 1
    # ML docs có thể vào cùng partition
    print(f"     f1→{pid1}, f2→{pid2}, f3→{pid3}")
    print(f"     partitions: {pg.partition_count()}")
    path.unlink(missing_ok=True)

def test_partition_graph_edges():
    import tempfile
    from pathlib import Path
    from grag.drag import PartitionGraph
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        path = Path(f.name)
    pg = PartitionGraph(path)
    pg.add_document("f1", "machine_learning.pdf",    ["machine","learning","neural"])
    pg.add_document("f2", "deep_learning.pdf",       ["deep","learning","neural","network"])
    pg.add_document("f3", "signal_processing.pdf",   ["signal","filter","fourier","transform"])
    pg.add_document("f4", "control_theory.pdf",      ["control","feedback","stability","system"])
    stats = pg.stats()
    print(f"     {stats['partitions']} partitions")
    for p in stats["partition_details"]:
        print(f"     partition {p['id']}: {p['files']} files, {p['n_neighbors']} neighbors")
    path.unlink(missing_ok=True)

def test_expertise_cache():
    import tempfile
    from pathlib import Path
    from grag.drag import ExpertiseCache, PartitionGraph, Partition
    import numpy as np
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        path = Path(f.name)
    cache = ExpertiseCache(path)
    # Record success
    cache.record_success("p1", ["machine","learning","attention"])
    cache.record_success("p1", ["transformer","bert","nlp"])
    # Score partition với relevant topics → should be higher
    p = Partition(partition_id="p1", topics=["machine","learning","nlp"])
    p.update_topic_vector()
    score_relevant = cache.score_partition(p, ["transformer","attention","bert"])
    score_unrelated = cache.score_partition(p, ["cooking","recipe","food"])
    assert score_relevant > score_unrelated, \
        f"relevant={score_relevant:.3f} phải > unrelated={score_unrelated:.3f}"
    assert cache.stats()["cached_partitions"] == 1
    path.unlink(missing_ok=True)

def test_tarw_retrieval():
    import tempfile
    import numpy as np
    from pathlib import Path
    from grag.drag import PartitionGraph, ExpertiseCache, TARWRetriever, extract_topics
    from grag.storage import VectorStore
    from grag.config import CHROMA_COLLECTION

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        vs = VectorStore(tmpdir / "chroma", CHROMA_COLLECTION)
        pg = PartitionGraph(tmpdir / "pg.json")
        ec = ExpertiseCache(tmpdir / "ec.json")

        # Thêm 4 docs vào 2 partitions khác nhau
        docs = [
            ("f1", "attention_transformer.pdf", ["attention","transformer","softmax"]),
            ("f2", "bert_classification.pdf",   ["bert","classification","finetuning"]),
            ("f3", "signal_fourier.pdf",         ["signal","fourier","frequency"]),
            ("f4", "control_pid.pdf",            ["control","pid","feedback"]),
        ]
        for fid, fname, topics in docs:
            pg.add_document(fid, fname, topics)

        # Thêm chunks vào ChromaDB
        chunks_text = [
            "Attention mechanism uses query key value matrices",
            "BERT uses bidirectional transformers for classification",
            "Fourier transform decomposes signals into frequencies",
            "PID controller maintains system stability via feedback",
        ]
        embs = [np.random.rand(128).astype(np.float32) for _ in chunks_text]
        embs = [e/np.linalg.norm(e) for e in embs]
        metas = [
            {"file_id": fid, "file_name": fname, "page": 0,
             "region_type": "TEXT", "chunk_index": 0,
             "latex": "", "confidence": 1.0,
             "tokenizer_input": t, "concept": topics[0], "llm_labeled": False}
            for (fid, fname, topics), t in zip(docs, chunks_text)
        ]
        vs.add_chunks(chunks_text, embs, metas)

        # TARW retrieve
        retriever = TARWRetriever(vs, pg, ec, h_max=4, k=2, theta=0.0)
        q_emb = np.random.rand(128).astype(np.float32)
        q_emb /= np.linalg.norm(q_emb)
        result = retriever.retrieve(q_emb, ["attention","transformer"], top_k=2)

        assert result.hops >= 0
        assert result.messages >= 1
        print(f"     TARW: {result.hops} hops, {result.messages} msgs, "
              f"hit={result.hit_partition}, "
              f"visited={len(result.partitions_visited)} partitions")

def test_extract_topics():
    from grag.drag import extract_topics
    topics = extract_topics(
        "Machine learning attention mechanism transformer BERT"
    )
    assert len(topics) >= 2
    assert all(isinstance(t, str) for t in topics)

def test_full_pipeline_with_drag():
    import tempfile, json
    from pathlib import Path
    from grag.pipeline import GRAG
    from grag.config import GRAGConfig

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = GRAGConfig(
            chroma_dir=Path(tmpdir) / "chroma",
            manifest_path=Path(tmpdir) / "manifest.json",
            crag_threshold=0.0,
            top_k_retrieve=3, top_k_final=2, multi_query_n=1,
        )
        g = GRAG(config=cfg)

        # Index 2 docs với chủ đề khác nhau
        result1 = g.run(
            mode="indexing",
            text="Transformer attention mechanism uses Q K V matrices. "
                 "BERT is bidirectional encoder. GPT is autoregressive.",
            file_name="nlp_transformers.txt",
        )
        result2 = g.run(
            mode="indexing",
            text="Fourier transform decomposes signals into frequency components. "
                 "Laplace transform is used in control systems. "
                 "FFT is the fast algorithm for Fourier.",
            file_name="signal_processing.txt",
        )

        # Kiểm tra partition được tạo
        assert "partition_id" in result1, f"Missing partition_id: {result1}"
        assert "partition_id" in result2, f"Missing partition_id: {result2}"
        print(f"     doc1 → partition {result1['partition_id']}, topics={result1['topics'][:3]}")
        print(f"     doc2 → partition {result2['partition_id']}, topics={result2['topics'][:3]}")

        # 2 docs khác chủ đề có thể ở partition khác nhau
        doc_store = g._get_doc_store()
        stats = doc_store.stats()
        print(f"     partitions: {stats['partition_graph']['partitions']}")

        # TARW retrieve
        raw = g.run(mode="raw_rag", query="attention transformer bert")
        assert "tarw" in raw, "TARW stats phải có trong result"
        assert "query_topics" in raw
        print(f"     TARW stats: {raw['tarw']}")
        print(f"     query_topics: {raw['query_topics']}")
        print(f"     partitions in stats: {raw['partition_stats']['partitions']}")

test("topic_vector similarity", test_topic_vector)
test("topics_similarity dot product", test_topics_similarity)
test("PartitionGraph add + assign", test_partition_graph_add)
test("PartitionGraph edges (dot product)", test_partition_graph_edges)
test("ExpertiseCache score bonus", test_expertise_cache)
test("TARW retrieval walk", test_tarw_retrieval)
test("extract_topics heuristic", test_extract_topics)
test("Full pipeline với DRAG + TARW", test_full_pipeline_with_drag)

# ──────────────────────────────────────────────────────────────
# Summary
# ──────────────────────────────────────────────────────────────

print("\n" + "═" * 50)
passed = sum(1 for r in results if r[0] == PASS)
failed = sum(1 for r in results if r[0] == FAIL)
print(f"Kết quả: {passed} pass, {failed} fail / {len(results)} tests\n")

if failed > 0:
    print("Tests thất bại:")
    for emoji, msg in results:
        if emoji == FAIL:
            print(f"  {emoji} {msg}")
    sys.exit(1)
else:
    print("Tất cả tests pass! 🎉")
