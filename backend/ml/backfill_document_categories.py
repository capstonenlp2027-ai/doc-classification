"""Backfill `predicted_category_id` for existing unclassified documents in Supabase.

Queries all documents dynamically where `predicted_category_id is None` and
`processing_status == 'ready'`, then runs `auto_classify_document()` using the
active OpenAlex classifier configured in `app.config.Config`.

Usage (from backend/):
  .\.venv\Scripts\python.exe ml\backfill_document_categories.py
"""

import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app.config import Config  # noqa: E402
from app.services.document_processor import auto_classify_document  # noqa: E402
from app.services.supabase_service import SupabaseService  # noqa: E402


def backfill_unclassified_documents():
    cfg = {key: getattr(Config, key) for key in dir(Config) if key.isupper()}
    service = SupabaseService(cfg)

    all_docs = service.list_documents()
    unclassified = [
        doc for doc in all_docs
        if doc.get("predicted_category_id") is None
        and doc.get("processing_status") == "ready"
    ]

    print(f"Found {len(unclassified)} unclassified ready document(s) out of {len(all_docs)} total.")
    results = []

    for doc in unclassified:
        doc_id = doc["id"]
        filename = doc["filename"]
        chunks = service.list_document_chunks(doc_id)
        pages = service.list_document_pages(doc_id)

        outcome = auto_classify_document(
            service=service,
            document_id=doc_id,
            chunks=chunks,
            pages=pages,
            config=cfg,
        )
        if outcome:
            pred = outcome["prediction"]
            cat = outcome["category"]
            print(
                f"  [OK] {filename} ({doc_id}) -> {cat['name']} "
                f"({pred['predicted_field_code']}, id={cat['id']}, "
                f"score={pred['decision_score']}, model={pred.get('active_model')})"
            )
            results.append(outcome)
        else:
            print(f"  [SKIP] {filename} ({doc_id}) -> auto-classification returned None")

    return results


if __name__ == "__main__":
    backfill_unclassified_documents()
