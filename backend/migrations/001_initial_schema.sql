-- =============================================================================
-- Migration: 001_initial_schema.sql
-- Project:   NLP-Based Semantic Search and Document Classification
-- Phase:     Phase 2 — Supabase Database Integration & Document Management
--
-- Notes:
--   1. Run this SQL in your Supabase Dashboard -> SQL Editor -> New Query.
--   2. Safe for future Supabase Auth: `user_id` columns are nullable UUIDs now
--      and ready to link to `auth.users(id)` in the final authentication phase.
--   3. Row Level Security (RLS) is enabled with NO public policies so direct
--      browser access via the anon key is denied by default. The Flask backend
--      uses the private SUPABASE_SERVICE_ROLE_KEY (which bypasses RLS safely
--      on the server side only) until user auth policies are added.
-- =============================================================================

-- Enable UUID generation helper
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- -----------------------------------------------------------------------------
-- 1. categories
-- Lookup table for arXiv research-paper classification labels.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.categories (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name        TEXT NOT NULL UNIQUE,
    description TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Seed the 9 chosen arXiv research-paper categories (idempotent)
INSERT INTO public.categories (name, description) VALUES
    ('cs.LG',     'Machine Learning'),
    ('cs.CL',     'Computation and Language (NLP)'),
    ('cs.CV',     'Computer Vision and Pattern Recognition'),
    ('cs.CR',     'Cryptography and Security'),
    ('cs.SE',     'Software Engineering'),
    ('cs.DB',     'Databases'),
    ('cs.RO',     'Robotics'),
    ('quant-ph',  'Quantum Physics'),
    ('q-bio.QM',  'Quantitative Methods (Biology)')
ON CONFLICT (name) DO NOTHING;

-- -----------------------------------------------------------------------------
-- 2. documents
-- Core metadata table for uploaded PDF files.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.documents (
    id                    UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id               UUID NULL,  -- Ready for auth.users(id) FK in final phase
    filename              TEXT NOT NULL,
    storage_path          TEXT NOT NULL UNIQUE,
    file_size             BIGINT NOT NULL CHECK (file_size > 0),
    file_type             TEXT NOT NULL DEFAULT 'application/pdf',
    content_hash          TEXT NULL,  -- SHA-256 hex digest for exact duplicate detection
    upload_date           TIMESTAMPTZ NOT NULL DEFAULT now(),
    processing_status     TEXT NOT NULL DEFAULT 'uploaded'
                          CHECK (processing_status IN ('uploaded', 'processing', 'ready', 'failed')),
    predicted_category_id UUID NULL REFERENCES public.categories(id) ON DELETE SET NULL,
    created_at            TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_documents_user_id
    ON public.documents(user_id);
CREATE INDEX IF NOT EXISTS idx_documents_upload_date
    ON public.documents(upload_date DESC);
CREATE INDEX IF NOT EXISTS idx_documents_processing_status
    ON public.documents(processing_status);
CREATE INDEX IF NOT EXISTS idx_documents_predicted_category_id
    ON public.documents(predicted_category_id);

-- Prevent exact duplicate PDF uploads (NULL hashes allowed if legacy rows exist)
CREATE UNIQUE INDEX IF NOT EXISTS idx_documents_unique_content_hash
    ON public.documents(content_hash)
    WHERE content_hash IS NOT NULL;

-- -----------------------------------------------------------------------------
-- 3. document_pages
-- Page-by-page extracted PDF text (populated starting in the NLP phase).
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.document_pages (
    id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id    UUID NOT NULL REFERENCES public.documents(id) ON DELETE CASCADE,
    page_number    INTEGER NOT NULL CHECK (page_number >= 1),
    extracted_text TEXT NOT NULL DEFAULT '',
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_document_pages_doc_page UNIQUE (document_id, page_number)
);

CREATE INDEX IF NOT EXISTS idx_document_pages_document_id
    ON public.document_pages(document_id);

-- -----------------------------------------------------------------------------
-- 4. document_chunks
-- Overlapping chunks linked to page ranges and FAISS vector IDs.
--   - content:        Readable text (for E5 embeddings, Groq RAG, UI snippets)
--   - processed_text: NLTK-cleaned text (for BM25 keyword search & TF-IDF)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.document_chunks (
    id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id    UUID NOT NULL REFERENCES public.documents(id) ON DELETE CASCADE,
    chunk_index    INTEGER NOT NULL CHECK (chunk_index >= 0),
    content        TEXT NOT NULL,
    processed_text TEXT NOT NULL DEFAULT '',
    page_start     INTEGER NOT NULL CHECK (page_start >= 1),
    page_end       INTEGER NOT NULL CHECK (page_end >= page_start),
    faiss_id       BIGINT NULL UNIQUE,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_document_chunks_doc_index UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_document_chunks_document_id
    ON public.document_chunks(document_id);

-- -----------------------------------------------------------------------------
-- 5. classification_results
-- Prediction history (and manual category overrides) per document.
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.classification_results (
    id                    UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id           UUID NOT NULL REFERENCES public.documents(id) ON DELETE CASCADE,
    predicted_category_id UUID NOT NULL REFERENCES public.categories(id) ON DELETE RESTRICT,
    confidence            DOUBLE PRECISION NULL CHECK (confidence >= 0 AND confidence <= 1),
    is_manual_override    BOOLEAN NOT NULL DEFAULT false,
    created_at            TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_classification_results_document_id
    ON public.classification_results(document_id);
CREATE INDEX IF NOT EXISTS idx_classification_results_category_id
    ON public.classification_results(predicted_category_id);

-- -----------------------------------------------------------------------------
-- Row Level Security (RLS) Baseline — Default Deny for Public / Anon Access
-- -----------------------------------------------------------------------------
-- Enabling RLS with NO anon policies keeps all tables private until Phase 8
-- (User Authentication), when per-user `auth.uid() = user_id` policies are added.
ALTER TABLE public.categories ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.document_pages ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.document_chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.classification_results ENABLE ROW LEVEL SECURITY;

-- Example Phase 8 (Authentication) policies to apply later:
-- ALTER TABLE public.documents
--   ADD CONSTRAINT fk_documents_user FOREIGN KEY (user_id) REFERENCES auth.users(id) ON DELETE CASCADE;
-- CREATE POLICY "Users manage own documents"
--   ON public.documents FOR ALL TO authenticated
--   USING (auth.uid() = user_id)
--   WITH CHECK (auth.uid() = user_id);
-- CREATE POLICY "Authenticated users read categories"
--   ON public.categories FOR SELECT TO authenticated
--   USING (true);
