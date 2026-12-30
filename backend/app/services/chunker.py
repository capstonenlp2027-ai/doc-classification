import re

DEFAULT_TARGET_WORDS = 300
DEFAULT_MAX_WORDS = 350
DEFAULT_OVERLAP_WORDS = 50

# Lightweight academic-aware sentence splitter (avoids splitting common abbreviations/decimals)
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'“])"
)


def _split_into_sentences(paragraph):
    """Split a paragraph into complete sentences without breaking abbreviations unnecessarily."""
    cleaned = re.sub(r"\s+", " ", paragraph).strip()
    if not cleaned:
        return []
    parts = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    return parts if parts else [cleaned]


def _split_oversized_sentence(text, max_words, page_number):
    """Fallback splitter only when a single sentence/block exceeds max_words."""
    words = text.split()
    segments = []
    for i in range(0, len(words), max_words):
        part = " ".join(words[i : i + max_words])
        segments.append(
            {
                "text": part,
                "word_count": len(part.split()),
                "page_number": page_number,
                "paragraph_break": i == 0,
            }
        )
    return segments


def _build_page_units(pages, max_words):
    """Convert extracted pages into ordered sentence units tagged with exact page numbers."""
    units = []
    for page in pages:
        page_number = int(page["page_number"])
        text = (page.get("extracted_text") or "").strip()
        if not text:
            continue

        paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
        for p_idx, paragraph in enumerate(paragraphs):
            sentences = _split_into_sentences(paragraph)
            for s_idx, sentence in enumerate(sentences):
                w_count = len(sentence.split())
                if w_count == 0:
                    continue
                if w_count > max_words:
                    units.extend(
                        _split_oversized_sentence(sentence, max_words, page_number)
                    )
                else:
                    units.append(
                        {
                            "text": sentence,
                            "word_count": w_count,
                            "page_number": page_number,
                            "paragraph_break": (p_idx > 0 and s_idx == 0),
                        }
                    )
    return units


def _join_units(units):
    """Reassemble sentence units cleanly, preserving paragraph breaks."""
    pieces = []
    for idx, unit in enumerate(units):
        if idx > 0:
            separator = "\n\n" if unit.get("paragraph_break") else " "
            pieces.append(separator)
        pieces.append(unit["text"])
    return "".join(pieces).strip()


def _take_overlap_units(units, overlap_words):
    """Carry tail complete sentences totaling approximately overlap_words."""
    if overlap_words <= 0 or not units:
        return []

    carried = []
    total = 0
    for unit in reversed(units):
        if carried and total + unit["word_count"] > overlap_words * 1.4:
            break
        carried.append(unit)
        total += unit["word_count"]
        if total >= overlap_words:
            break

    carried.reverse()
    return carried


def chunk_pages(
    pages,
    target_words=DEFAULT_TARGET_WORDS,
    max_words=DEFAULT_MAX_WORDS,
    overlap_words=DEFAULT_OVERLAP_WORDS,
):
    """Split page-by-page extracted text into overlapping, page-tracked chunks.

    Each returned chunk preserves:
      - chunk_index (0, 1, 2, ...)
      - content (original readable text, paragraph/sentence boundaries preserved)
      - page_start (first page number represented in this chunk)
      - page_end (last page number represented in this chunk)
      - word_count (number of whitespace-delimited words)
    """
    if not pages:
        return []

    units = _build_page_units(pages, max_words=max_words)
    if not units:
        return []

    chunks = []
    current_units = []
    current_words = 0
    unit_idx = 0

    while unit_idx < len(units):
        unit = units[unit_idx]

        # If adding this sentence stays within max_words (or chunk is still empty), append it
        if not current_units or (
            current_words < target_words
            and current_words + unit["word_count"] <= max_words
        ):
            current_units.append(unit)
            current_words += unit["word_count"]
            unit_idx += 1
            continue

        # Finalize current chunk
        content = _join_units(current_units)
        chunks.append(
            {
                "chunk_index": len(chunks),
                "content": content,
                "page_start": min(u["page_number"] for u in current_units),
                "page_end": max(u["page_number"] for u in current_units),
                "word_count": len(content.split()),
            }
        )

        # Prepare next chunk with ~overlap_words of complete trailing sentences
        overlap_units = _take_overlap_units(current_units, overlap_words)
        # Ensure forward progress even if overlap equals the whole previous chunk
        if len(overlap_units) >= len(current_units) and overlap_units:
            overlap_units = overlap_units[1:]

        current_units = list(overlap_units)
        current_words = sum(u["word_count"] for u in current_units)

    # Flush final chunk
    if current_units:
        content = _join_units(current_units)
        chunks.append(
            {
                "chunk_index": len(chunks),
                "content": content,
                "page_start": min(u["page_number"] for u in current_units),
                "page_end": max(u["page_number"] for u in current_units),
                "word_count": len(content.split()),
            }
        )

    return chunks
