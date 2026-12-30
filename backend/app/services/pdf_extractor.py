import re

import fitz  # PyMuPDF

from app.utils.errors import AppError

# PDFs with fewer total words than this across all pages are flagged as scanned.
MIN_SCANNED_WORD_THRESHOLD = 10


class PdfExtractionError(AppError):
    """Raised when a PDF cannot yield usable selectable text."""

    def __init__(self, message, code="PDF_EXTRACTION_FAILED", is_scanned=False, page_count=0):
        super().__init__(message, status_code=422, code=code)
        self.is_scanned = is_scanned
        self.page_count = page_count


def normalize_extracted_text(text):
    """Lightly clean extracted PDF text while keeping grammar and punctuation intact."""
    if not text:
        return ""

    # Standardize line endings and remove null bytes / soft hyphens
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = cleaned.replace("\x00", "").replace("\u00ad", "")

    # Repair line-wrap hyphenation (e.g., "informa-\ntion" -> "information")
    # Preserve real hyphenated compounds where the newline is absent (e.g., "self-attention")
    cleaned = re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", cleaned)

    # Collapse spaces/tabs within each line and trim line edges
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.split("\n")]

    # Rebuild text, collapsing 3+ blank lines down to a single paragraph break
    rebuilt = "\n".join(lines)
    rebuilt = re.sub(r"\n{3,}", "\n\n", rebuilt)
    return rebuilt.strip()



def _normalize_table_cell(value):
    """Normalize whitespace in a single extracted table cell."""
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def _cluster_words_into_rows(words, y_tolerance=4.0, col_gap=10.0):
    """Group PyMuPDF word tuples into horizontal rows of multi-word cells."""
    if not words:
        return []
    sorted_words = sorted(words, key=lambda w: ((w[1] + w[3]) / 2.0, w[0]))
    row_groups = []
    for w in sorted_words:
        y_mid = (w[1] + w[3]) / 2.0
        if not row_groups or abs(y_mid - row_groups[-1]["y_mid"]) > y_tolerance:
            row_groups.append({"y_mid": y_mid, "words": [w]})
        else:
            row_groups[-1]["words"].append(w)

    rows = []
    for grp in row_groups:
        line_words = sorted(grp["words"], key=lambda w: w[0])
        cells = []
        for x0, y0, x1, y1, text, *_ in line_words:
            clean = _normalize_table_cell(text)
            if not clean:
                continue
            if cells and (x0 - cells[-1]["x1"]) <= col_gap:
                cells[-1]["text"] = f"{cells[-1]['text']} {clean}"
                cells[-1]["x1"] = max(cells[-1]["x1"], x1)
            else:
                cells.append({"x0": x0, "x1": x1, "text": clean})
        if cells:
            rows.append({"y_mid": grp["y_mid"], "cells": cells})
    return rows


def _extract_borderless_tables(page):
    """Fallback detector for borderless multi-column tables using word coordinates."""
    get_words = getattr(page, "get_words", None) or getattr(page, "get_text", None)
    if not callable(get_words):
        return []
    words = page.get_text("words") if hasattr(page, "get_text") else []
    rows = _cluster_words_into_rows(words)
    if len(rows) < 4:
        return []

    # Locate contiguous runs of >= 3 rows with matching column count (>= 3) & aligned x0
    blocks = []
    i = 0
    while i < len(rows):
        n_cols = len(rows[i]["cells"])
        if n_cols < 3:
            i += 1
            continue
        j = i + 1
        while j < len(rows) and len(rows[j]["cells"]) == n_cols:
            if (rows[j]["y_mid"] - rows[j - 1]["y_mid"]) > 28.0:
                break
            if any(
                abs(rows[j]["cells"][c]["x0"] - rows[i]["cells"][c]["x0"]) > 30.0
                for c in range(n_cols)
            ):
                break
            j += 1
        if (j - i) >= 3:
            blocks.append((i, j, n_cols))
            i = j
        else:
            i += 1

    tables = []
    for start_idx, end_idx, n_cols in blocks:
        data_slice = rows[start_idx:end_idx]
        col_centers = [
            sum((r["cells"][c]["x0"] + r["cells"][c]["x1"]) / 2.0 for r in data_slice)
            / len(data_slice)
            for c in range(n_cols)
        ]

        # Collect header rows immediately above data_slice (within 55 pt, stopping at large gaps)
        header_rows = []
        prev_y = data_slice[0]["y_mid"]
        for k in range(start_idx - 1, max(-1, start_idx - 4), -1):
            gap = prev_y - rows[k]["y_mid"]
            if gap > 32.0:
                break
            header_rows.append(rows[k])
            prev_y = rows[k]["y_mid"]
        header_rows.reverse()

        if not header_rows:
            continue

        # Assign cells from header rows to columns:
        # 1. Lowest header row maps 1-to-1 to nearest columns (subheaders).
        sub_row = header_rows[-1]
        col_subheaders = [[] for _ in range(n_cols)]
        for cell in sub_row["cells"]:
            cx = (cell["x0"] + cell["x1"]) / 2.0
            c_idx = min(range(n_cols), key=lambda c: abs(col_centers[c] - cx))
            col_subheaders[c_idx].append(cell["text"])
        has_bottom_subheader = [bool(s) for s in col_subheaders]

        # 2. Upper header rows: cells left of all subheaders fill empty leading columns;
        #    remaining group headers label all populated subheader columns closest to them.
        first_sub_x0 = min(cell["x0"] for cell in sub_row["cells"])
        group_cells = []
        for h_row in header_rows[:-1]:
            for cell in h_row["cells"]:
                if cell["x0"] < first_sub_x0:
                    empty_left = [c for c in range(n_cols) if not col_subheaders[c]]
                    if empty_left:
                        col_subheaders[empty_left[0]].append(cell["text"])
                        continue
                group_cells.append(cell)

        col_groups = [[] for _ in range(n_cols)]
        if group_cells:
            for c in range(n_cols):
                # Only attach a group prefix to columns that had a bottom-row subheader
                if not has_bottom_subheader[c]:
                    continue
                best_cell = min(
                    group_cells,
                    key=lambda cell: abs(((cell["x0"] + cell["x1"]) / 2.0) - col_centers[c]),
                )
                cleaned_group = re.sub(r"\s*\([^)]*\)\s*$", "", best_cell["text"]).strip()
                if cleaned_group:
                    col_groups[c].append(cleaned_group)

        headers = [
            " ".join(col_groups[c] + col_subheaders[c]).strip()
            for c in range(n_cols)
        ]
        if not all(headers):
            continue

        data_rows = [[c["text"] for c in r["cells"]] for r in data_slice]
        tables.append({"headers": headers, "rows": data_rows})

    return tables


def _extract_page_tables(page):
    """Extract structured tables while safely falling back when detection fails.

    The first extracted row is treated as the header row. Original page text
    remains separate and unchanged. Complex or ambiguous header structures
    are preserved as extracted rather than guessed.
    """
    try:
        find_tables = getattr(page, "find_tables", None)
        if not callable(find_tables):
            return []

        detection = find_tables()
        detected_tables = getattr(detection, "tables", []) or []
        structured_tables = []

        for detected_table in detected_tables:
            raw_rows = detected_table.extract() or []
            normalized_rows = [
                [_normalize_table_cell(cell) for cell in row]
                for row in raw_rows
                if row is not None
            ]

            if len(normalized_rows) < 2:
                continue

            headers = normalized_rows[0]
            if not any(headers):
                continue

            data_rows = [
                row for row in normalized_rows[1:]
                if any(row)
            ]

            if not data_rows:
                continue

            structured_tables.append({
                "headers": headers,
                "rows": data_rows,
            })

        if structured_tables:
            return structured_tables

        return _extract_borderless_tables(page)

    except Exception:
        # Table detection is supplementary; never fail normal PDF extraction.
        return []

def _clean_metadata_value(value):
    if not value or not isinstance(value, str):
        return None
    cleaned = re.sub(r"\s+", " ", value).strip()
    return cleaned or None


def extract_pdf_bytes(file_bytes):
    """Extract PDF metadata and page-by-page readable text using PyMuPDF.

    Returns a dictionary containing:
      - metadata: { title, author, page_count }
      - pages: list of { page_number, extracted_text, word_count, has_text, extraction_warning }
      - total_word_count: int
      - is_scanned: bool
      - warnings: list[str]
    """
    if not file_bytes:
        raise PdfExtractionError(
            "PDF content is empty (0 bytes).",
            code="EMPTY_PDF",
        )

    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise PdfExtractionError(
            f"Unable to open PDF — the file appears corrupted or unsupported: {exc}",
            code="CORRUPTED_PDF",
        ) from exc

    try:
        if doc.needs_pass:
            raise PdfExtractionError(
                "Password-protected PDFs are not supported. Please upload an unlocked PDF.",
                code="ENCRYPTED_PDF",
                page_count=len(doc),
            )

        page_count = len(doc)
        if page_count == 0:
            raise PdfExtractionError(
                "The PDF contains 0 pages.",
                code="EMPTY_PDF",
                page_count=0,
            )

        raw_meta = doc.metadata or {}
        metadata = {
            "title": _clean_metadata_value(raw_meta.get("title")),
            "author": _clean_metadata_value(raw_meta.get("author")),
            "page_count": page_count,
        }

        pages = []
        warnings = []
        total_word_count = 0
        pages_with_images = 0

        for idx in range(page_count):
            page_number = idx + 1
            page_warning = None
            page_tables = []

            try:
                page = doc.load_page(idx)
                raw_text = page.get_text("text") or ""
                page_tables = _extract_page_tables(page)
                if not raw_text.strip():
                    try:
                        if page.get_images(full=False):
                            pages_with_images += 1
                    except Exception:
                        pass
            except Exception as page_exc:
                raw_text = ""
                page_warning = f"Extraction warning on page {page_number}: {page_exc}"
                warnings.append(page_warning)

            cleaned_text = normalize_extracted_text(raw_text)
            word_count = len(cleaned_text.split()) if cleaned_text else 0
            has_text = word_count > 0

            if not has_text and not page_warning:
                page_warning = "No selectable text found on this page (blank or image-only)."
                warnings.append(f"Page {page_number}: {page_warning}")

            total_word_count += word_count
            pages.append(
                {
                    "page_number": page_number,
                    "extracted_text": cleaned_text,
                    "word_count": word_count,
                    "has_text": has_text,
                    "extraction_warning": page_warning,
                    "tables": page_tables,
                }
            )

        # Detect scanned or completely empty-text PDFs
        is_scanned = total_word_count < MIN_SCANNED_WORD_THRESHOLD and (
            pages_with_images > 0 or total_word_count == 0
        )

        if total_word_count == 0:
            if pages_with_images > 0:
                raise PdfExtractionError(
                    "Scanned PDF detected: images were found, but no selectable text exists. "
                    "OCR is not enabled in this version.",
                    code="SCANNED_PDF_DETECTED",
                    is_scanned=True,
                    page_count=page_count,
                )
            raise PdfExtractionError(
                "No selectable text could be extracted from this PDF. It may be blank or scanned.",
                code="SCANNED_PDF_DETECTED",
                is_scanned=True,
                page_count=page_count,
            )

        if is_scanned:
            raise PdfExtractionError(
                "Scanned or image-only PDF detected: insufficient selectable text extracted. "
                "OCR is not enabled in this version.",
                code="SCANNED_PDF_DETECTED",
                is_scanned=True,
                page_count=page_count,
            )

        return {
            "metadata": metadata,
            "pages": pages,
            "total_word_count": total_word_count,
            "is_scanned": False,
            "warnings": warnings,
        }
    finally:
        doc.close()
