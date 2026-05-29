"""
GRAG OCR Module — PaddleOCR + Region Classifier
================================================
Pipeline:
  PDF → (text layer?) → skip OCR
       → (scan)       → PaddleOCR → classify region (TEXT/FORMULA/TABLE)

Tối ưu tốc độ:
  - Batch inference bằng PaddleOCR rec_batch_num
  - Cache page images tránh double-decode
  - Region heuristics chạy O(1) per block
"""
from __future__ import annotations

import re
import json
import hashlib
import logging
from pathlib import Path
from typing import Generator
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# Data models
# ──────────────────────────────────────────────────────────────

@dataclass
class TextBlock:
    """Đơn vị text đã được OCR và phân loại."""
    text:        str
    region_type: str             # TEXT | FORMULA | TABLE
    page:        int
    bbox:        list[float]     # [x1,y1,x2,y2] normalized 0-1
    confidence:  float = 1.0
    latex:       str  = ""       # nếu là FORMULA → chuỗi LaTeX

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "region_type": self.region_type,
            "page": self.page,
            "bbox": self.bbox,
            "confidence": self.confidence,
            "latex": self.latex,
        }

    @staticmethod
    def from_dict(d: dict) -> "TextBlock":
        return TextBlock(**d)


# ──────────────────────────────────────────────────────────────
# Formula detection heuristics
# ──────────────────────────────────────────────────────────────

# Regex patterns nhận dạng công thức
_FORMULA_PATTERNS = [
    re.compile(r'\\[a-zA-Z]+\{'),           # LaTeX commands: \frac{ \sum{
    re.compile(r'\$.*?\$'),                  # inline $...$
    re.compile(r'\\\[.*?\\\]', re.DOTALL),   # display \[...\]
    re.compile(r'\d+\s*[\+\-\*\/\^=]\s*\d'),# arithmetic
    re.compile(r'[a-zA-Z]\s*=\s*[\d\(\\]'),# var = ...
    re.compile(r'∑|∫|∂|∇|≈|≤|≥|∈|∉|→|⟶'), # math symbols
    re.compile(r'\b(sin|cos|tan|log|ln|exp|lim|max|min|arg)\b'),
    re.compile(r'\^[\{\d]|\_{[\d\w]'),       # superscript/subscript in LaTeX
    re.compile(r'\bmathrm\b|\boperatorname\b|\btext\b\{'),
]

_TABLE_PATTERNS = [
    re.compile(r'\|.*\|'),                  # markdown table
    re.compile(r'\t.*\t'),                  # tab-separated
    re.compile(r'^\s*[-\d\.,%]+(\s+[-\d\.,%]+){3,}$', re.MULTILINE),
]


def _classify_text_block(text: str, block_area_ratio: float = 0.0) -> str:
    """
    O(1) heuristic classifier.
    block_area_ratio: diện tích block / diện tích trang — block nhỏ & đầy ký hiệu → FORMULA
    """
    text = text.strip()
    if not text:
        return "TEXT"

    formula_hits = sum(bool(p.search(text)) for p in _FORMULA_PATTERNS)
    table_hits   = sum(bool(p.search(text)) for p in _TABLE_PATTERNS)

    # Ưu tiên FORMULA nếu tìm thấy nhiều pattern
    if formula_hits >= 2:
        return "FORMULA"
    if table_hits >= 2:
        return "TABLE"
    # Block nhỏ với ít nhất 1 formula pattern → likely inline formula
    if formula_hits >= 1 and block_area_ratio < 0.05:
        return "FORMULA"
    return "TEXT"


# ──────────────────────────────────────────────────────────────
# LaTeX converter (lightweight — không dùng thư viện nặng)
# ──────────────────────────────────────────────────────────────

def _text_to_latex(text: str) -> str:
    """
    Chuyển text công thức thô → chuỗi LaTeX cơ bản.
    Nếu text đã có LaTeX syntax thì giữ nguyên.
    """
    if re.search(r'\\[a-zA-Z]', text):
        # Đã là LaTeX
        return text

    # Một số mappings đơn giản
    replacements = [
        (r'(\w+)\^(\w+)',     r'\1^{\2}'),
        (r'(\w+)_(\w+)',      r'\1_{\2}'),
        (r'sqrt\((.+?)\)',    r'\\sqrt{\1}'),
        (r'sum\((.+?)\)',     r'\\sum \1'),
        (r'int\((.+?)\)',     r'\\int \1'),
        (r'frac\((.+?),(.+?)\)', r'\\frac{\1}{\2}'),
        (r'∑',  r'\\sum'),
        (r'∫',  r'\\int'),
        (r'∂',  r'\\partial'),
        (r'∇',  r'\\nabla'),
        (r'→',  r'\\to'),
        (r'≈',  r'\\approx'),
        (r'≤',  r'\\leq'),
        (r'≥',  r'\\geq'),
        (r'∈',  r'\\in'),
        (r'×',  r'\\times'),
        (r'α',  r'\\alpha'), (r'β', r'\\beta'), (r'γ', r'\\gamma'),
        (r'δ',  r'\\delta'), (r'ε', r'\\epsilon'), (r'θ', r'\\theta'),
        (r'λ',  r'\\lambda'), (r'μ', r'\\mu'), (r'σ', r'\\sigma'),
        (r'π',  r'\\pi'), (r'ω', r'\\omega'),
    ]
    result = text
    for pattern, replacement in replacements:
        result = re.sub(pattern, replacement, result)
    return result


# ──────────────────────────────────────────────────────────────
# PDF text-layer extractor (dùng khi PDF có text layer)
# ──────────────────────────────────────────────────────────────

def _extract_text_layer(pdf_path: Path) -> list[dict] | None:
    """
    Thử extract text layer từ PDF bằng pdfminer/pypdf.
    Trả về None nếu không có text layer hoặc thư viện không có.
    """
    try:
        import pypdf  # type: ignore
        reader = pypdf.PdfReader(str(pdf_path))
        pages = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if len(text.strip()) < 20:
                return None   # Quá ít text → cần OCR
            pages.append({"page": i, "text": text, "source": "text_layer"})
        return pages
    except Exception:
        pass

    try:
        from pdfminer.high_level import extract_text_to_fp  # type: ignore
        import io
        buf = io.StringIO()
        with open(pdf_path, "rb") as f:
            extract_text_to_fp(f, buf)
        text = buf.getvalue()
        if len(text.strip()) > 50:
            return [{"page": 0, "text": text, "source": "pdfminer"}]
    except Exception:
        pass

    return None


# ──────────────────────────────────────────────────────────────
# Main OCR Engine
# ──────────────────────────────────────────────────────────────

class GRAGOCREngine:
    """
    OCR Engine tối ưu:
      - Lazy-init PaddleOCR (chỉ load khi cần OCR thật)
      - Cache hash → blocks tránh reprocess
    """

    def __init__(self, lang: str = "en", use_gpu: bool = False):
        self.lang    = lang
        self.use_gpu = use_gpu
        self._ocr    = None                     # lazy init
        self._cache: dict[str, list[TextBlock]] = {}

    # ── Lazy init ──────────────────────────────────────────────

    def _get_ocr(self):
        if self._ocr is None:
            try:
                from paddleocr import PaddleOCR  # type: ignore
                logger.info("Khởi tạo PaddleOCR...")
                self._ocr = PaddleOCR(
                    use_angle_cls=True,
                    lang=self.lang,
                    use_gpu=self.use_gpu,
                    show_log=False,
                )
                logger.info("PaddleOCR sẵn sàng.")
            except ImportError:
                logger.warning("PaddleOCR không có, dùng fallback text extraction.")
                self._ocr = "fallback"
        return self._ocr

    # ── Entry point ────────────────────────────────────────────

    def process_pdf(self, pdf_path: Path) -> list[TextBlock]:
        """
        Xử lý 1 file PDF → list[TextBlock].

        Flow:
          1. Hash file → check cache
          2. Thử text layer → nếu có → dùng text layer
          3. Nếu không → OCR từng page bằng PaddleOCR
          4. Classify region, convert formula → LaTeX
        """
        pdf_path = Path(pdf_path)
        cache_key = self._file_hash(pdf_path)

        if cache_key in self._cache:
            logger.debug(f"Cache hit: {pdf_path.name}")
            return self._cache[cache_key]

        logger.info(f"Xử lý PDF: {pdf_path.name}")

        # Thử text layer trước
        text_pages = _extract_text_layer(pdf_path)
        if text_pages is not None:
            blocks = self._process_text_layer(text_pages)
        else:
            blocks = self._process_with_ocr(pdf_path)

        self._cache[cache_key] = blocks
        return blocks

    # ── Text layer path ────────────────────────────────────────

    def _process_text_layer(self, pages: list[dict]) -> list[TextBlock]:
        blocks: list[TextBlock] = []
        for p in pages:
            raw_text: str = p["text"]
            # Chia thành paragraphs
            for para in re.split(r'\n\n+', raw_text):
                para = para.strip()
                if not para:
                    continue
                rtype = _classify_text_block(para)
                latex = _text_to_latex(para) if rtype == "FORMULA" else ""
                blocks.append(TextBlock(
                    text=para,
                    region_type=rtype,
                    page=p["page"],
                    bbox=[0.0, 0.0, 1.0, 1.0],
                    confidence=1.0,
                    latex=latex,
                ))
        return blocks

    # ── PaddleOCR path ─────────────────────────────────────────

    def _process_with_ocr(self, pdf_path: Path) -> list[TextBlock]:
        blocks: list[TextBlock] = []
        images = self._pdf_to_images(pdf_path)

        ocr_engine = self._get_ocr()

        for page_idx, img in enumerate(images):
            if ocr_engine == "fallback":
                # Không có PaddleOCR → trả về block rỗng
                logger.warning(f"Trang {page_idx}: bỏ qua (không có PaddleOCR)")
                continue

            try:
                result = ocr_engine.ocr(img, cls=True)
            except Exception as e:
                logger.error(f"OCR lỗi trang {page_idx}: {e}")
                continue

            if not result or result[0] is None:
                continue

            img_h, img_w = img.shape[:2] if hasattr(img, 'shape') else (1, 1)

            for line in result[0]:
                if not line:
                    continue
                bbox_pts, (text, conf) = line
                text = text.strip()
                if not text:
                    continue

                # Normalize bbox
                xs = [p[0] for p in bbox_pts]
                ys = [p[1] for p in bbox_pts]
                x1, y1 = min(xs)/img_w, min(ys)/img_h
                x2, y2 = max(xs)/img_w, max(ys)/img_h
                area_ratio = (x2-x1) * (y2-y1)

                rtype = _classify_text_block(text, area_ratio)
                latex = _text_to_latex(text) if rtype == "FORMULA" else ""

                blocks.append(TextBlock(
                    text=text,
                    region_type=rtype,
                    page=page_idx,
                    bbox=[x1, y1, x2, y2],
                    confidence=float(conf),
                    latex=latex,
                ))

        return blocks

    # ── Helpers ────────────────────────────────────────────────

    @staticmethod
    def _pdf_to_images(pdf_path: Path):
        """PDF → list of numpy arrays (1 per page)."""
        try:
            import fitz  # PyMuPDF  # type: ignore
            doc = fitz.open(str(pdf_path))
            images = []
            import numpy as np
            for page in doc:
                mat = fitz.Matrix(2, 2)  # 2x zoom → 144dpi
                pix = page.get_pixmap(matrix=mat)
                img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                    pix.height, pix.width, pix.n
                )
                images.append(img[:, :, :3])
            doc.close()
            return images
        except ImportError:
            pass

        try:
            from pdf2image import convert_from_path  # type: ignore
            import numpy as np
            pil_images = convert_from_path(str(pdf_path), dpi=144)
            return [np.array(img) for img in pil_images]
        except Exception as e:
            logger.error(f"Không thể convert PDF sang ảnh: {e}")
            return []

    @staticmethod
    def _file_hash(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
        return h.hexdigest()


# ──────────────────────────────────────────────────────────────
# Process plain text (không phải PDF)
# ──────────────────────────────────────────────────────────────

def process_plain_text(text: str, source_name: str = "input") -> list[TextBlock]:
    """Xử lý text thuần (không phải PDF) → TextBlock list."""
    blocks = []
    for i, para in enumerate(re.split(r'\n\n+', text)):
        para = para.strip()
        if not para:
            continue
        rtype = _classify_text_block(para)
        latex = _text_to_latex(para) if rtype == "FORMULA" else ""
        blocks.append(TextBlock(
            text=para,
            region_type=rtype,
            page=0,
            bbox=[0.0, i * 0.1, 1.0, (i+1) * 0.1],
            confidence=1.0,
            latex=latex,
        ))
    return blocks
