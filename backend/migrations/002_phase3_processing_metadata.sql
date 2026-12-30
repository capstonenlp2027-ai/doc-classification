-- =============================================================================
-- Migration: 002_phase3_processing_metadata.sql
-- Project:   NLP-Based Semantic Search and Document Classification
-- Phase:     Phase 3 — PDF Extraction, NLTK Preprocessing & Chunking
--
-- Notes:
--   1. Run this in Supabase Dashboard -> SQL Editor AFTER 001_initial_schema.sql.
--   2. Strictly additive (uses IF NOT EXISTS) — does not modify or drop data.
-- =============================================================================

-- Extend documents table with PDF metadata & processing status diagnostics
ALTER TABLE public.documents
    ADD COLUMN IF NOT EXISTS title            TEXT NULL,
    ADD COLUMN IF NOT EXISTS author           TEXT NULL,
    ADD COLUMN IF NOT EXISTS page_count       INTEGER NOT NULL DEFAULT 0 CHECK (page_count >= 0),
    ADD COLUMN IF NOT EXISTS chunk_count      INTEGER NOT NULL DEFAULT 0 CHECK (chunk_count >= 0),
    ADD COLUMN IF NOT EXISTS word_count       INTEGER NOT NULL DEFAULT 0 CHECK (word_count >= 0),
    ADD COLUMN IF NOT EXISTS is_scanned       BOOLEAN NOT NULL DEFAULT false,
    ADD COLUMN IF NOT EXISTS processing_error TEXT NULL,
    ADD COLUMN IF NOT EXISTS processed_at     TIMESTAMPTZ NULL;

-- Extend document_pages with per-page extraction diagnostics
ALTER TABLE public.document_pages
    ADD COLUMN IF NOT EXISTS word_count         INTEGER NOT NULL DEFAULT 0 CHECK (word_count >= 0),
    ADD COLUMN IF NOT EXISTS has_text           BOOLEAN NOT NULL DEFAULT true,
    ADD COLUMN IF NOT EXISTS extraction_warning TEXT NULL;

-- Extend document_chunks with word count metadata
ALTER TABLE public.document_chunks
    ADD COLUMN IF NOT EXISTS word_count INTEGER NOT NULL DEFAULT 0 CHECK (word_count >= 0);

-- Helpful index for filtering scanned PDFs if needed later
CREATE INDEX IF NOT EXISTS idx_documents_is_scanned
    ON public.documents(is_scanned)
    WHERE is_scanned = true;
