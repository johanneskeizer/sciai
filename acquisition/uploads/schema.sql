-- Schema for uploaded documents
-- This allows users to manually upload documents that aren't from PubMed or PD monitoring

CREATE SCHEMA IF NOT EXISTS uploads;

-- Main table for uploaded documents
CREATE TABLE IF NOT EXISTS uploads.documents (
    id SERIAL PRIMARY KEY,
    filename TEXT NOT NULL,
    original_filename TEXT NOT NULL,
    file_type TEXT NOT NULL,  -- pdf, txt, docx, md, html
    content_hash TEXT UNIQUE NOT NULL,
    title TEXT,
    content_text TEXT,
    metadata JSONB DEFAULT '{}',  -- author, date, tags, etc.
    uploaded_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    uploaded_by TEXT,
    file_size_bytes INTEGER,
    page_count INTEGER,
    word_count INTEGER
);

-- Chunks from uploaded documents (similar to papers)
CREATE TABLE IF NOT EXISTS uploads.chunks (
    chunk_id SERIAL PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES uploads.documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    section TEXT,
    text TEXT NOT NULL,
    char_start INTEGER,
    char_end INTEGER,
    weav_synced BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Weaviate sync tracking
-- Note: Embeddings are stored in Weaviate, not PostgreSQL
CREATE TABLE IF NOT EXISTS uploads.weaviate_sync (
    chunk_id INTEGER PRIMARY KEY REFERENCES uploads.chunks(chunk_id) ON DELETE CASCADE,
    synced_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_documents_content_hash ON uploads.documents(content_hash);
CREATE INDEX IF NOT EXISTS idx_documents_uploaded_at ON uploads.documents(uploaded_at DESC);
CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON uploads.chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_weav_synced ON uploads.chunks(weav_synced);
