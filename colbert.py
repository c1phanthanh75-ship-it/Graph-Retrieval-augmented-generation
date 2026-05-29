"""
GRAG ColBERT Tokenizer & Embedding
===================================
Pipeline per chunk:
  tokens → ColBERT late-interaction embeddings → mean pooling → normalize → ChromaDB

ColBERT late-interaction:
  - Mỗi token có 1 vector riêng (khác BERT chỉ lấy [CLS])
  - Tại retrieval: MaxSim(Q_tokens, D_tokens) → sum
  - Trong indexing: dùng mean pooling để lưu 1 vector per chunk
  - Tại query time: có thể dùng full token matrix để tính MaxSim chính xác hơn

Tối ưu tốc độ:
  - Batch encode với padding
  - Half-precision (float16) nếu CUDA available
  - Lazy model load
"""
from __future__ import annotations

import math
import logging
import warnings
from typing import TypeAlias

import numpy as np

logger = logging.getLogger(__name__)

# Type aliases
TokenList:  TypeAlias = list[str]
EmbedArray: TypeAlias = np.ndarray   # shape (d,)
TokenMatrix: TypeAlias = np.ndarray  # shape (n_tokens, d)


# ──────────────────────────────────────────────────────────────
# ColBERT Tokenizer
# ──────────────────────────────────────────────────────────────

class ColBERTTokenizer:
    """
    Wrapper quanh HuggingFace tokenizer cho ColBERT.
    Hỗ trợ cả word-level chunking và subword tokenization.
    """

    QUERY_TOKEN  = "[Q]"
    DOC_TOKEN    = "[D]"
    MASK_TOKEN   = "[MASK]"

    def __init__(self, model_name: str, max_len: int = 512):
        self.model_name = model_name
        self.max_len    = max_len
        self._tok       = None

    def _get_tok(self):
        if self._tok is None:
            try:
                from transformers import AutoTokenizer  # type: ignore
                logger.info(f"Load tokenizer: {self.model_name}")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self._tok = AutoTokenizer.from_pretrained(
                        self.model_name,
                        use_fast=True,
                    )
                logger.info("Tokenizer sẵn sàng.")
            except Exception as e:
                logger.warning(f"Không load được ColBERT tokenizer: {e}. Dùng word tokenizer.")
                self._tok = "word_fallback"
        return self._tok

    def tokenize_query(self, text: str) -> dict:
        """Tokenize query với [Q] prefix."""
        return self._tokenize(f"{self.QUERY_TOKEN} {text}", is_query=True)

    def tokenize_doc(self, text: str) -> dict:
        """Tokenize document chunk với [D] prefix."""
        return self._tokenize(f"{self.DOC_TOKEN} {text}", is_query=False)

    def _tokenize(self, text: str, is_query: bool) -> dict:
        tok = self._get_tok()

        if tok == "word_fallback":
            return self._word_tokenize(text, is_query)

        try:
            encoding = tok(
                text,
                max_length=self.max_len,
                padding="max_length" if is_query else "longest",
                truncation=True,
                return_tensors="pt",
            )
            return {
                "input_ids":      encoding["input_ids"],
                "attention_mask": encoding["attention_mask"],
                "token_type_ids": encoding.get("token_type_ids"),
            }
        except Exception:
            return self._word_tokenize(text, is_query)

    @staticmethod
    def _word_tokenize(text: str, is_query: bool) -> dict:
        """Fallback word-level tokenization → trả về dict tương thích."""
        import re
        words = re.findall(r'\b\w+\b', text.lower())
        return {"words": words, "is_query": is_query, "raw_text": text}

    # ── Chunking helper (word level, tối ưu tốc độ) ────────────

    @staticmethod
    def chunk_words(
        text: str,
        max_words: int = 200,
        overlap: int = 30,
    ) -> list[str]:
        """
        Chia text thành các chunk theo word.
        Overlap giúp không mất ngữ cảnh ở biên.
        O(n) một lần quét.
        """
        import re
        words = re.findall(r'\S+', text)
        if len(words) <= max_words:
            return [text]

        chunks = []
        start = 0
        while start < len(words):
            end = min(start + max_words, len(words))
            chunk = " ".join(words[start:end])
            chunks.append(chunk)
            if end == len(words):
                break
            start = end - overlap   # overlap để không mất context biên

        return chunks

    @staticmethod
    def chunk_subword(
        text: str,
        max_tokens: int = 200,
        overlap: int = 30,
        model_name: str = "bert-base-uncased",
    ) -> list[str]:
        """
        Chia text bằng subword tokenizer (chậm hơn nhưng chính xác hơn).
        Dùng khi cần precision cao hơn tốc độ.
        """
        try:
            from transformers import AutoTokenizer  # type: ignore
            tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
            ids = tok.encode(text, add_special_tokens=False)
            chunks = []
            for i in range(0, len(ids), max_tokens - overlap):
                chunk_ids = ids[i: i + max_tokens]
                chunks.append(tok.decode(chunk_ids, skip_special_tokens=True))
            return chunks if chunks else [text]
        except Exception:
            return ColBERTTokenizer.chunk_words(text, max_tokens, overlap)


# ──────────────────────────────────────────────────────────────
# ColBERT Encoder
# ──────────────────────────────────────────────────────────────

class ColBERTEncoder:
    """
    Late-interaction encoder.
    Indexing: mean_pool(token_embeddings) → 1 vector per chunk
    Query:    token_matrix → MaxSim scoring
    """

    def __init__(self, model_name: str, dim: int = 128):
        self.model_name = model_name
        self.dim        = dim
        self._model     = None
        self._tok_enc   = ColBERTTokenizer(model_name)

    def _get_model(self):
        if self._model is None:
            try:
                import torch
                from transformers import AutoModel  # type: ignore
                logger.info(f"Load ColBERT model: {self.model_name}")
                self._model = AutoModel.from_pretrained(self.model_name)
                if torch.cuda.is_available():
                    self._model = self._model.half().cuda()
                    logger.info("Dùng GPU (float16)")
                self._model.eval()
                logger.info("ColBERT model sẵn sàng.")
            except Exception as e:
                logger.warning(f"Không load được ColBERT model: {e}. Dùng TF-IDF fallback.")
                self._model = "tfidf_fallback"
        return self._model

    # ── Encoding ───────────────────────────────────────────────

    def encode_doc(self, text: str) -> EmbedArray:
        """
        Encode 1 document chunk → vector shape (dim,).
        Dùng mean pooling trên token embeddings.
        """
        return self._encode_text(text, is_query=False)

    def encode_query(self, text: str) -> EmbedArray:
        """Encode query → vector shape (dim,)."""
        return self._encode_text(text, is_query=True)

    def encode_query_tokens(self, text: str) -> TokenMatrix:
        """
        Encode query → token matrix shape (n_tokens, dim).
        Dùng cho MaxSim scoring trong late-interaction.
        """
        model = self._get_model()
        if model == "tfidf_fallback":
            vec = self._tfidf_encode(text)
            return vec.reshape(1, -1)

        try:
            import torch
            encoding = self._tok_enc.tokenize_query(text)
            if "words" in encoding:
                vec = self._tfidf_encode(text)
                return vec.reshape(1, -1)

            with torch.no_grad():
                input_ids      = encoding["input_ids"]
                attention_mask = encoding["attention_mask"]

                if torch.cuda.is_available():
                    input_ids      = input_ids.cuda()
                    attention_mask = attention_mask.cuda()

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                token_embs = outputs.last_hidden_state[0]  # (seq_len, hidden)

                # Project → dim nếu hidden != dim
                token_embs = self._project(token_embs, model)

                # Mask padding tokens
                mask = attention_mask[0].bool()
                token_embs = token_embs[mask]

                # L2 normalize per token
                norms = token_embs.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                token_embs = token_embs / norms

            return token_embs.cpu().float().numpy()
        except Exception as e:
            logger.error(f"encode_query_tokens lỗi: {e}")
            return self._tfidf_encode(text).reshape(1, -1)

    def _encode_text(self, text: str, is_query: bool) -> EmbedArray:
        model = self._get_model()
        if model == "tfidf_fallback":
            return self._tfidf_encode(text)

        try:
            import torch
            encoding = (
                self._tok_enc.tokenize_query(text)
                if is_query
                else self._tok_enc.tokenize_doc(text)
            )

            if "words" in encoding:
                return self._tfidf_encode(text)

            with torch.no_grad():
                input_ids      = encoding["input_ids"]
                attention_mask = encoding["attention_mask"]

                if torch.cuda.is_available():
                    input_ids      = input_ids.cuda()
                    attention_mask = attention_mask.cuda()

                outputs    = model(input_ids=input_ids, attention_mask=attention_mask)
                token_embs = outputs.last_hidden_state[0]   # (seq_len, hidden)
                token_embs = self._project(token_embs, model)

                # Mean pooling (bỏ padding)
                mask = attention_mask[0].unsqueeze(-1).float()
                pooled = (token_embs * mask).sum(0) / mask.sum(0).clamp(min=1e-8)

                # L2 normalize
                norm   = pooled.norm().clamp(min=1e-8)
                pooled = pooled / norm

            return pooled.cpu().float().numpy()

        except Exception as e:
            logger.error(f"encode_text lỗi: {e}")
            return self._tfidf_encode(text)

    # ── Projection linear head (ColBERT dim reduction) ─────────

    def _project(self, tensor, model):
        """Nếu model có linear projection head → áp dụng."""
        try:
            if hasattr(model, "linear"):
                tensor = model.linear(tensor)
        except Exception:
            pass
        # Nếu hidden dim > self.dim → truncate (không tối ưu nhưng an toàn)
        if tensor.shape[-1] > self.dim:
            tensor = tensor[..., :self.dim]
        return tensor

    # ── MaxSim scoring ─────────────────────────────────────────

    def maxsim_score(
        self,
        query_matrix: TokenMatrix,
        doc_vector: EmbedArray,
    ) -> float:
        """
        Late-interaction MaxSim:
          score = sum over query tokens of max cosine sim with doc tokens.
        Với indexing dùng mean pooling, doc_vector chỉ là 1 vector.
        """
        # query_matrix: (n_q, d), doc_vector: (d,)
        doc_mat = doc_vector.reshape(1, -1)  # (1, d)
        sims    = query_matrix @ doc_mat.T    # (n_q, 1)
        return float(sims.max(axis=1).sum())

    # ── TF-IDF fallback ────────────────────────────────────────

    _tfidf_vocab: dict[str, int] = {}
    _tfidf_idf:   dict[str, float] = {}
    _tfidf_docs:  list[str] = []

    def _tfidf_encode(self, text: str) -> EmbedArray:
        """
        Lightweight TF-IDF fallback khi không load được transformer.
        Trả về dense vector bằng hashing trick → dim chiều.
        """
        import re
        from collections import Counter

        words = re.findall(r'\b\w+\b', text.lower())
        if not words:
            return np.zeros(self.dim, dtype=np.float32)

        counts = Counter(words)
        total  = sum(counts.values())

        vec = np.zeros(self.dim, dtype=np.float32)
        for word, cnt in counts.items():
            idx = hash(word) % self.dim
            tf  = cnt / total
            idf = math.log(1 + 1 / (1 + self._tfidf_idf.get(word, 0)))
            vec[idx] += tf * idf

        norm = np.linalg.norm(vec)
        if norm > 1e-8:
            vec = vec / norm
        return vec

    # ── Batch encoding ─────────────────────────────────────────

    def encode_batch(self, texts: list[str], is_query: bool = False) -> list[EmbedArray]:
        """Batch encode nhiều texts → list vectors."""
        return [
            self._encode_text(t, is_query=is_query)
            for t in texts
        ]
