import io
import uuid
from unittest.mock import MagicMock, patch

import fitz  # PyMuPDF
import pytest

from app import create_app
from app.config import Config
from app.services.chunker import chunk_pages
from app.services.document_processor import process_document_pipeline
from app.services.pdf_extractor import PdfExtractionError, extract_pdf_bytes
from app.services.text_preprocessor import preprocess_text


def _make_text_pdf(pages_text, title="Test Paper", author="Ada Lovelace"):
    """Build a real in-memory PDF using PyMuPDF for deterministic tests."""
    doc = fitz.open()
    doc.set_metadata({"title": title, "author": author})
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_textbox(fitz.Rect(50, 50, 550, 750), text, fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _make_blank_pdf(num_pages=2):
    doc = fitz.open()
    for _ in range(num_pages):
        doc.new_page()
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _make_image_only_pdf():
    """Create a PDF containing an embedded raster image with zero selectable text."""
    doc = fitz.open()
    page = doc.new_page()
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 50, 50), 0)
    pix.clear_with(200)
    page.insert_image(fitz.Rect(50, 50, 250, 250), pixmap=pix)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _generate_sentences(prefix, count, words_each=14):
    """Generate clean, distinct sentences for chunk size & overlap tests."""
    filler = " ".join(["semantic", "vector", "retrieval", "model", "learns", "context", "across", "documents", "reliably"])
    return " ".join(
        f"{prefix} sentence {i} explains how {filler}." for i in range(count)
    )


class Phase3TestConfig(Config):
    TESTING = True
    SUPABASE_URL = "https://example.supabase.co"
    SUPABASE_SERVICE_ROLE_KEY = "test-service-role-key"


class InMemoryDocumentService:
    """Minimal fake SupabaseService verifying idempotent reprocessing & failure cleanup."""

    def __init__(self, doc_id):
        self.doc_id = doc_id
        self.doc = {
            "id": doc_id,
            "filename": "research.pdf",
            "storage_path": f"shared/{doc_id}/research.pdf",
            "processing_status": "uploaded",
            "page_count": 0,
            "chunk_count": 0,
            "word_count": 0,
            "is_scanned": False,
            "processing_error": None,
        }
        self.pages = []
        self.chunks = []
        self.storage_deleted = False

    def update_document(self, doc_id, updates, user_id=None):
        assert doc_id == self.doc_id
        self.doc.update(updates)
        return dict(self.doc)

    def clear_document_pages_and_chunks(self, doc_id):
        self.pages = [p for p in self.pages if p["document_id"] != doc_id]
        self.chunks = [c for c in self.chunks if c["document_id"] != doc_id]

    def replace_document_pages_and_chunks(self, doc_id, page_rows, chunk_rows):
        self.clear_document_pages_and_chunks(doc_id)
        self.pages.extend(page_rows)
        self.chunks.extend(chunk_rows)


# -----------------------------------------------------------------------------
# 1. PDF Extraction Tests (PyMuPDF)
# -----------------------------------------------------------------------------
def test_extract_single_page_pdf_with_metadata():
    sample = (
        "Transformer architectures use self-attention to model long-range "
        "dependencies across sequences without recurrent connections."
    )
    pdf_bytes = _make_text_pdf([sample], title="Attention Study", author="Jane Doe")

    result = extract_pdf_bytes(pdf_bytes)
    assert result["is_scanned"] is False
    assert result["metadata"]["title"] == "Attention Study"
    assert result["metadata"]["author"] == "Jane Doe"
    assert result["metadata"]["page_count"] == 1
    assert len(result["pages"]) == 1
    assert result["pages"][0]["page_number"] == 1
    assert result["pages"][0]["has_text"] is True
    assert "self-attention" in result["pages"][0]["extracted_text"]


def test_extract_multipage_pdf_preserves_numbers_and_flags_blank_page():
    p1 = "First page describes neural information retrieval using dense embeddings and lexical BM25 scoring."
    p2 = ""  # Blank middle page — must NOT be silently dropped!
    p3 = "Third page evaluates Precision at K and Mean Reciprocal Rank across diverse research queries."

    pdf_bytes = _make_text_pdf([p1, p2, p3])
    result = extract_pdf_bytes(pdf_bytes)

    assert result["metadata"]["page_count"] == 3
    assert [p["page_number"] for p in result["pages"]] == [1, 2, 3]
    assert result["pages"][0]["has_text"] is True
    assert result["pages"][1]["has_text"] is False
    assert result["pages"][1]["extraction_warning"] is not None
    assert result["pages"][2]["has_text"] is True
    assert len(result["warnings"]) >= 1


def test_extract_empty_bytes_raises():
    with pytest.raises(PdfExtractionError) as exc_info:
        extract_pdf_bytes(b"")
    assert exc_info.value.code == "EMPTY_PDF"


def test_extract_corrupted_pdf_raises():
    with pytest.raises(PdfExtractionError) as exc_info:
        extract_pdf_bytes(b"%PDF-1.4 corrupted garbage bytes !!!")
    assert exc_info.value.code == "CORRUPTED_PDF"


def test_extract_blank_pdf_detected_as_scanned():
    pdf_bytes = _make_blank_pdf(num_pages=2)
    with pytest.raises(PdfExtractionError) as exc_info:
        extract_pdf_bytes(pdf_bytes)
    assert exc_info.value.code == "SCANNED_PDF_DETECTED"
    assert exc_info.value.is_scanned is True
    assert exc_info.value.page_count == 2


def test_extract_image_only_scanned_pdf_detected():
    pdf_bytes = _make_image_only_pdf()
    with pytest.raises(PdfExtractionError) as exc_info:
        extract_pdf_bytes(pdf_bytes)
    assert exc_info.value.code == "SCANNED_PDF_DETECTED"
    assert exc_info.value.is_scanned is True


# -----------------------------------------------------------------------------
# 2. NLTK Preprocessing Tests
# -----------------------------------------------------------------------------
def test_preprocess_preserves_negations_and_scientific_terms():
    raw = (
        "The TF-IDF baseline does NOT require GPU training! "
        "It handles cs.LG papers without overfitting, and studies show "
        "models improving rapidly across benchmarks."
    )
    processed = preprocess_text(raw)

    # Original string remains untouched
    assert "does NOT require" in raw
    # Lowercased & punctuation stripped around words
    assert processed == processed.lower()
    assert "!" not in processed
    # Stopwords removed
    tokens = processed.split()
    assert "the" not in tokens
    assert "does" not in tokens
    assert "and" not in tokens
    # Negations PRESERVED
    assert "not" in tokens
    assert "without" in tokens
    # Scientific / technical terms PRESERVED
    assert "tf-idf" in tokens
    assert "cs.lg" in tokens
    # Lemmatization works (e.g., "models" -> "model", "papers" -> "paper")
    assert "model" in tokens
    assert "paper" in tokens


# -----------------------------------------------------------------------------
# 3. Intelligent Chunking Tests
# -----------------------------------------------------------------------------
def test_chunking_size_overlap_and_page_tracking():
    pages = [
        {"page_number": 1, "extracted_text": _generate_sentences("Alpha", 28)},
        {"page_number": 2, "extracted_text": _generate_sentences("Beta", 28)},
        {"page_number": 3, "extracted_text": _generate_sentences("Gamma", 20)},
    ]

    chunks = chunk_pages(pages, target_words=300, max_words=350, overlap_words=50)

    assert len(chunks) >= 3
    # Stable sequential chunk indices
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))

    # Non-final chunks stay near 250–350 words target range
    for ch in chunks[:-1]:
        assert 220 <= ch["word_count"] <= 350

    # Overlap check: trailing sentence of chunk 0 appears at start of chunk 1
    first_tail_words = " ".join(chunks[0]["content"].split()[-12:])
    assert first_tail_words in chunks[1]["content"]

    # Page range tracking spans from page 1 through page 3 accurately
    assert chunks[0]["page_start"] == 1
    assert chunks[-1]["page_end"] == 3
    for ch in chunks:
        assert 1 <= ch["page_start"] <= ch["page_end"] <= 3


# -----------------------------------------------------------------------------
# 4. Pipeline Reprocessing & Failure Handling Tests
# -----------------------------------------------------------------------------
def test_pipeline_preserves_content_and_reprocesses_without_duplicates():
    doc_id = str(uuid.uuid4())
    service = InMemoryDocumentService(doc_id)

    text_p1 = "Deep learning models do NOT generalize well without proper regularization. " * 10
    text_p2 = "Hybrid BM25 and E5-small-v2 retrieval combines exact keywords with semantic meaning. " * 10
    pdf_bytes = _make_text_pdf([text_p1, text_p2], title="Hybrid Paper")

    res1 = process_document_pipeline(service, doc_id, pdf_bytes)
    assert res1["document"]["processing_status"] == "ready"
    assert res1["document"]["page_count"] == 2
    assert res1["document"]["chunk_count"] == len(service.chunks)
    assert len(service.pages) == 2

    first_chunk_count = len(service.chunks)
    sample_chunk = service.chunks[0]
    # Dual representation preserved!
    assert "do NOT generalize" in sample_chunk["content"]
    assert sample_chunk["processed_text"] != sample_chunk["content"]
    assert "not" in sample_chunk["processed_text"].split()

    # Reprocess the exact same PDF — MUST NOT create duplicate pages or chunks
    res2 = process_document_pipeline(service, doc_id, pdf_bytes)
    assert res2["document"]["processing_status"] == "ready"
    assert len(service.pages) == 2
    assert len(service.chunks) == first_chunk_count


def test_pipeline_failure_marks_failed_and_clears_partial_records():
    doc_id = str(uuid.uuid4())
    service = InMemoryDocumentService(doc_id)

    # Seed stale rows from an imaginary previous attempt
    service.pages = [{"document_id": doc_id, "page_number": 1}]
    service.chunks = [{"document_id": doc_id, "chunk_index": 0}]

    res = process_document_pipeline(service, doc_id, _make_image_only_pdf())
    assert res["document"]["processing_status"] == "failed"
    assert res["document"]["is_scanned"] is True
    assert res["document"]["chunk_count"] == 0
    assert "Scanned" in res["document"]["processing_error"]
    assert service.pages == []
    assert service.chunks == []
    assert service.storage_deleted is False


# -----------------------------------------------------------------------------
# 5. New Flask API Endpoint Tests (/pages, /chunks, /reprocess)
# -----------------------------------------------------------------------------
@patch("app.routes.document_routes.SupabaseService")
def test_pages_chunks_and_reprocess_endpoints(mock_service_cls):
    doc_id = str(uuid.uuid4())
    pdf_bytes = _make_text_pdf(
        ["Quantum error correction uses surface codes to stabilize fragile qubits in noisy hardware. " * 6]
    )

    mock_service = MagicMock()
    mock_service.get_document.return_value = {
        "id": doc_id,
        "filename": "quantum.pdf",
        "storage_path": f"shared/{doc_id}/quantum.pdf",
        "processing_status": "ready",
    }
    mock_service.list_document_pages.return_value = [
        {"id": "p1", "page_number": 1, "extracted_text": "Sample page", "word_count": 2, "has_text": True}
    ]
    mock_service.list_document_chunks.return_value = [
        {
            "id": "c1",
            "chunk_index": 0,
            "content": "Sample readable content.",
            "processed_text": "sample readable content",
            "page_start": 1,
            "page_end": 1,
            "word_count": 3,
        }
    ]
    mock_service.download_pdf_from_storage.return_value = pdf_bytes
    mock_service.update_document.side_effect = lambda _id, updates, user_id=None: {
        "id": doc_id,
        "filename": "quantum.pdf",
        **updates,
    }
    mock_service_cls.return_value = mock_service

    client = create_app(Phase3TestConfig).test_client()

    # GET /pages
    r_pages = client.get(f"/api/documents/{doc_id}/pages")
    assert r_pages.status_code == 200
    assert r_pages.get_json()["data"]["page_count"] == 1

    # GET /chunks
    r_chunks = client.get(f"/api/documents/{doc_id}/chunks")
    assert r_chunks.status_code == 200
    assert r_chunks.get_json()["data"]["chunks"][0]["content"] == "Sample readable content."
    assert r_chunks.get_json()["data"]["chunks"][0]["processed_text"] == "sample readable content"

    # POST /reprocess
    r_reproc = client.post(f"/api/documents/{doc_id}/reprocess")
    assert r_reproc.status_code == 200
    assert r_reproc.get_json()["data"]["document"]["processing_status"] == "ready"
    mock_service.replace_document_pages_and_chunks.assert_called_once()


# -----------------------------------------------------------------------------
# 6. Structured PDF Table Extraction Tests
# -----------------------------------------------------------------------------
def _make_table_pdf():
    """Create a bordered PDF table with distinct Accuracy and Precision columns."""
    doc = fitz.open()
    page = doc.new_page()

    x = [40, 145, 270, 395, 505, 570]
    y = [100, 145, 190, 235]

    rows = [
        ["Classifier", "Accuracy\nWithout", "Accuracy\nWith",
         "Precision\nWithout", "Precision\nWith"],
        ["XGB", "83.0%", "70.8%", "85%", "80%"],
        ["CGB", "85.1%", "82.1%", "84%", "82%"],
    ]

    for yy in y:
        page.draw_line((x[0], yy), (x[-1], yy), color=(0, 0, 0))
    for xx in x:
        page.draw_line((xx, y[0]), (xx, y[-1]), color=(0, 0, 0))

    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            page.insert_textbox(
                fitz.Rect(x[c] + 4, y[r] + 5, x[c + 1] - 4, y[r + 1] - 4),
                value,
                fontsize=8,
            )

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_extract_pdf_preserves_table_headers_and_row_values():
    pdf_bytes = _make_table_pdf()
    result = extract_pdf_bytes(pdf_bytes)

    assert len(result["pages"]) == 1

    tables = result["pages"][0]["tables"]
    assert len(tables) == 1

    table = tables[0]

    assert table["headers"] == [
        "Classifier",
        "Accuracy Without",
        "Accuracy With",
        "Precision Without",
        "Precision With",
    ]

    assert table["rows"] == [
        ["XGB", "83.0%", "70.8%", "85%", "80%"],
        ["CGB", "85.1%", "82.1%", "84%", "82%"],
    ]
def _make_borderless_table_pdf():
    """Create a borderless table with grouped, multi-row headers."""
    doc = fitz.open()
    page = doc.new_page()

    # Table title
    page.insert_text((50, 70), "Table 5. Performance of classifiers", fontsize=10)

    # Grouped headings
    page.insert_text((145, 110), "Classifier", fontsize=9)
    page.insert_text((245, 100), "Accuracy (%)", fontsize=9)
    page.insert_text((405, 100), "Precision (%)", fontsize=9)

    # Subheadings
    headers = [
        (190, "Without"),
        (255, "With"),
        (315, "% Change"),
        (365, "Without"),
        (430, "With"),
        (490, "% Change"),
    ]

    for x, text in headers:
        page.insert_text((x, 120), text, fontsize=8)

    # Data rows: no borders or grid lines
    rows = [
        ["XGB", "83%", "70.8%", "-12.2%", "85%", "80%", "-5%"],
        ["CGB", "85.1%", "82.1%", "-3%", "84%", "82%", "-2%"],
        ["RF", "84.4%", "78.4%", "-10%", "85%", "81%", "-4%"],
        ["LR", "81.5%", "68.9%", "-12.6%", "77%", "79%", "+2%"],
        ["SVM", "83.9%", "67%", "-16.9%", "83%", "81%", "-2%"],
    ]

    columns = [55, 195, 260, 320, 370, 435, 495]

    for row_index, row in enumerate(rows):
        y = 150 + row_index * 18
        for x, value in zip(columns, row):
            page.insert_text((x, y), value, fontsize=9)

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_extract_pdf_recognizes_borderless_tables():
    pdf_bytes = _make_borderless_table_pdf()
    result = extract_pdf_bytes(pdf_bytes)

    tables = result["pages"][0]["tables"]

    assert len(tables) == 1

    table = tables[0]

    assert table["headers"] == [
        "Classifier",
        "Accuracy Without",
        "Accuracy With",
        "Accuracy % Change",
        "Precision Without",
        "Precision With",
        "Precision % Change",
    ]

    assert table["rows"][0] == [
        "XGB", "83%", "70.8%", "-12.2%", "85%", "80%", "-5%"
    ]

    assert table["rows"][-1] == [
        "SVM", "83.9%", "67%", "-16.9%", "83%", "81%", "-2%"
    ]
