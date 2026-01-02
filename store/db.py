#!/usr/bin/env python3
"""
apps/sciai/store/db.py - SciAI-specific database access functions

This module was moved from appstack/store/db.py because it contains
SciAI-specific logic (ops.*, pubmed.*, docs.* schemas) and should not be
in the shared appstack package.

Key functions:
- connect(): Get database connection for SciAI
- insert_chunks/embeddings: Store processed data
- mark_synced: Track Weaviate sync status
- select_chunks_missing_embeddings: Find chunks needing embedding

Note: File selection for chunking is now in runner.py (select_files_needing_chunks)
      which queries docs.files - the canonical source.
"""

from __future__ import annotations
import os
import psycopg
from psycopg.rows import tuple_row
from typing import List, Tuple, Optional
import json
from _infra.config import load_settings
settings = load_settings()

def connect():
    """Get database connection for SciAI"""
    dsn = os.getenv("PG_DSN_SCIAI") or os.getenv("PG_DSN")
    if not dsn:
        raise RuntimeError("PG_DSN_SCIAI or PG_DSN not set")

    # Convert SQLAlchemy URL if needed
    if dsn.startswith('postgresql+psycopg2://'):
        dsn = dsn.replace('postgresql+psycopg2://', 'postgresql://')

    return psycopg.connect(dsn, autocommit=False)


# ============================================================================
# Statistics and diagnostics
# ============================================================================

def count_files_by_status(conn) -> dict:
    """Count files in docs.files by their status."""
    with conn.cursor() as cur:
        cur.execute("""
            SELECT status, COUNT(*) as count
            FROM docs.files
            WHERE path IS NOT NULL
            GROUP BY status
            ORDER BY count DESC
        """)
        return {row[0] or 'null': row[1] for row in cur.fetchall()}


def count_files_by_content_type(conn) -> dict:
    """Count files by content_type (pdf vs html)."""
    with conn.cursor() as cur:
        cur.execute("""
            SELECT 
                CASE 
                    WHEN content_type ILIKE '%%pdf%%' OR mime ILIKE '%%pdf%%' THEN 'pdf'
                    WHEN content_type ILIKE '%%html%%' OR mime ILIKE '%%html%%' THEN 'html'
                    ELSE 'other'
                END as file_type,
                COUNT(*) as count
            FROM docs.files
            WHERE path IS NOT NULL
            GROUP BY 1
            ORDER BY count DESC
        """)
        return {row[0]: row[1] for row in cur.fetchall()}


# ============================================================================
# Weaviate sync functions
# ============================================================================

def select_for_upload(conn, limit: int):
    """
    Returns rows ready for Weaviate upload where we haven't flagged synced.
    Properly converts PostgreSQL array to Python list for vectors.
    """
    ensure_weav_synced_flag(conn)
    with conn.cursor(row_factory=tuple_row) as cur:
        cur.execute("""
            SELECT
                c.paper_id,
                c.chunk_id,
                c."text",
                p.pmid,
                e.vector
            FROM ops.chunks c
            JOIN ops.chunk_embeddings e ON e.chunk_id = c.chunk_id
            LEFT JOIN pubmed.papers p ON p.paper_id = c.paper_id
            WHERE c.weav_synced IS NOT TRUE
            ORDER BY c.paper_id, c.chunk_id
            LIMIT %s
        """, (limit,))

        rows = cur.fetchall()

        # Convert PostgreSQL arrays to Python lists
        result = []
        for paper_id, chunk_id, text, pmid, vector in rows:
            if vector is not None:
                if not isinstance(vector, list):
                    vector = list(vector)
                vector = [float(x) for x in vector]
            result.append((paper_id, chunk_id, text, pmid, vector))

        return result


def ensure_weav_synced_flag(conn):
    """Ensure weav_synced column exists on ops.chunks"""
    with conn.cursor() as cur:
        cur.execute("""
            ALTER TABLE ops.chunks
            ADD COLUMN IF NOT EXISTS weav_synced BOOLEAN DEFAULT FALSE
        """)
    conn.commit()


def mark_synced(conn, items: List[Tuple[int, int]]):
    """Mark chunks as synced to Weaviate"""
    chunk_ids = [chunk_id for _, chunk_id in items]
    with conn.cursor() as cur:
        cur.execute("""
            UPDATE ops.chunks
            SET weav_synced = TRUE
            WHERE chunk_id = ANY(%s)
        """, (chunk_ids,))


# ============================================================================
# Chunk and embedding management
# ============================================================================

def select_chunks_missing_embeddings(conn, limit: int):
    """Select chunks that don't have embeddings yet"""
    with conn.cursor() as cur:
        cur.execute("""
            SELECT c.paper_id, c.chunk_id, c.text
            FROM ops.chunks c
            LEFT JOIN ops.chunk_embeddings e ON e.chunk_id = c.chunk_id
            WHERE e.chunk_id IS NULL
            LIMIT %s
        """, (limit,))
        return cur.fetchall()


def insert_chunks(conn, paper_id: int, chunks: List[dict]) -> int:
    """Insert chunks for a paper"""
    count = 0
    with conn.cursor() as cur:
        for chunk in chunks:
            cur.execute("""
                INSERT INTO ops.chunks (paper_id, section_id, text, token_len)
                VALUES (%s, %s, %s, %s)
                RETURNING chunk_id
            """, (
                paper_id,
                chunk.get('section_id', 0),
                chunk.get('text', ''),
                chunk.get('token_len'),
            ))
            count += 1
    return count


def insert_embeddings(conn, items: List[Tuple[int, int, str]], vectors: List[List[float]]):
    """Insert embeddings for chunks"""
    with conn.cursor() as cur:
        for (paper_id, chunk_id, _), vector in zip(items, vectors):
            vector_json = json.dumps(vector)

            cur.execute("""
                INSERT INTO ops.chunk_embeddings (chunk_id, paper_id, dim, vector)
                VALUES (%s, %s, %s, %s::jsonb)
                ON CONFLICT (chunk_id) DO UPDATE
                SET vector = EXCLUDED.vector,
                    dim = EXCLUDED.dim,
                    updated_at = NOW()
            """, (
                chunk_id,
                paper_id,
                len(vector),
                vector_json,
            ))


# ============================================================================
# Verification helpers
# ============================================================================

def verify_vector_in_weaviate(paper_id: int, chunk_id: int):
    """
    Verify a specific chunk has its vector properly stored in Weaviate.
    Returns: (has_vector: bool, vector_length: int, sample: list)
    """
    import weaviate
    from store.weav import connect as weav_connect, stable_uuid

    client = weav_connect()
    try:
        col = client.collections.get('ClSciAI_Fulltext')
        uuid = stable_uuid(paper_id, chunk_id)

        obj = col.query.fetch_object_by_id(uuid, include_vector=True)

        if obj and obj.vector:
            if 'default' in obj.vector:
                vec = obj.vector['default']
                return (True, len(vec), vec[:5])
            else:
                return (True, len(obj.vector), obj.vector[:5] if isinstance(obj.vector, list) else [])
        return (False, 0, [])
    finally:
        client.close()


def get_file_statistics(conn) -> dict:
    """Get comprehensive statistics about files and chunks"""
    stats = {}

    with conn.cursor() as cur:
        # Files by status
        cur.execute("""
            SELECT status, COUNT(*) as count
            FROM docs.files
            WHERE path IS NOT NULL
            GROUP BY status
        """)
        stats['files_by_status'] = {row[0] or 'null': row[1] for row in cur.fetchall()}

        # Files by content type
        cur.execute("""
            SELECT 
                CASE 
                    WHEN content_type ILIKE '%%pdf%%' OR mime ILIKE '%%pdf%%' THEN 'pdf'
                    WHEN content_type ILIKE '%%html%%' OR mime ILIKE '%%html%%' THEN 'html'
                    ELSE 'other'
                END as file_type,
                COUNT(*) as count
            FROM docs.files
            WHERE path IS NOT NULL
            GROUP BY 1
        """)
        stats['files_by_type'] = {row[0]: row[1] for row in cur.fetchall()}

        # Total chunks
        cur.execute("SELECT COUNT(*) FROM ops.chunks")
        stats['total_chunks'] = cur.fetchone()[0]

        # Total embeddings
        cur.execute("SELECT COUNT(*) FROM ops.chunk_embeddings")
        stats['total_embeddings'] = cur.fetchone()[0]

        # Chunks without embeddings
        cur.execute("""
            SELECT COUNT(*)
            FROM ops.chunks c
            LEFT JOIN ops.chunk_embeddings e ON e.chunk_id = c.chunk_id
            WHERE e.chunk_id IS NULL
        """)
        stats['chunks_missing_embeddings'] = cur.fetchone()[0]

        # Chunks synced to Weaviate
        cur.execute("SELECT COUNT(*) FROM ops.chunks WHERE weav_synced = TRUE")
        stats['chunks_synced'] = cur.fetchone()[0]

    return stats