-- =============================================================================
-- Migration: 003_phase4_e5_embeddings.sql
-- Project:   NLP-Based Semantic Search and Document Classification
-- Phase:     Phase 4 — E5 Semantic Embeddings Generation (intfloat/e5-small-v2)
--
-- Notes:
--   1. Run this in Supabase Dashboard -> SQL Editor AFTER 001 and 002 migrations.
--   2. Strictly additive (uses IF NOT EXISTS) — never modifies `content` or
--      `processed_text` or deletes existing documents/pages/chunks.
--   3. Storage Choice: Uses `pgvector` (`vector(384)`) because Supabase enables
--      it natively in one line, stores 384-dim float32 vectors compactly (~1.5 KB
--      per chunk), and enforces exact 384-dimension validity at the database level.
--      (Note: pgvector is NOT mandatory for FAISS itself; we will still build our
--      local FAISS index in the next phase by reading these saved vectors.)
-- =============================================================================

-- Enable pgvector extension (built into Supabase PostgreSQL)
CREATE EXTENSION IF NOT EXISTS vector;

-- Add embedding columns directly on document_chunks (guarantees 1:1 chunk-to-vector
-- mapping and prevents duplicate embeddings when regenerating)
ALTER TABLE public.document_chunks
    ADD COLUMN IF NOT EXISTS embedding       vector(384) NULL,
    ADD COLUMN IF NOT EXISTS embedding_model TEXT NULL,
    ADD COLUMN IF NOT EXISTS embedding_dim   INTEGER NULL CHECK (embedding_dim IS NULL OR embedding_dim = 384),
    ADD COLUMN IF NOT EXISTS embedded_at     TIMESTAMPTZ NULL;

-- Track document-level embedding generation status & counts
ALTER TABLE public.documents
    ADD COLUMN IF NOT EXISTS embedding_status     TEXT NOT NULL DEFAULT 'not_generated'
        CHECK (embedding_status IN ('not_generated', 'processing', 'completed', 'failed')),
    ADD COLUMN IF NOT EXISTS embedded_chunk_count INTEGER NOT NULL DEFAULT 0
        CHECK (embedded_chunk_count >= 0),
    ADD COLUMN IF NOT EXISTS embedding_model      TEXT NULL,
    ADD COLUMN IF NOT EXISTS embedding_error      TEXT NULL,
    ADD COLUMN IF NOT EXISTS embedded_at          TIMESTAMPTZ NULL;

CREATE INDEX IF NOT EXISTS idx_documents_embedding_status
    ON public.documents(embedding_status);

CREATE INDEX IF NOT EXISTS idx_document_chunks_missing_embedding
    ON public.document_chunks(document_id)
    WHERE embedding IS NULL;
