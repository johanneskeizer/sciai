#!/usr/bin/env python3
"""
uploads_to_weaviate.py - Sync uploaded document chunks to Weaviate ClSciAI_Misc

Syncs chunks from uploads.chunks to Weaviate ClSciAI_Misc collection 
with source='upload'.

Usage:
    python uploads_to_weaviate.py [--limit N] [--batch-size N]
"""
import os
import sys
import logging
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime
from sentence_transformers import SentenceTransformer
import weaviate
import uuid


from store import db as dbh
from _infra.config import load_settings

# Import unified misc module
from misc_weaviate import (
    ensure_misc_collection,
    upload_misc_content,
    upload_misc_batch,
    MISC_COLLECTION
)

settings = load_settings()

EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "pritamdeka/S-PubMedBert-MS-MARCO")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("UploadsWeaviateSync")


# ---------- Data Fetcher ----------

def fetch_chunks_to_sync(limit: int = 1000) -> List[Dict[str, Any]]:
    """Fetch chunks that need to be synced to Weaviate."""
    try:
        with dbh.connect() as conn:
            with conn.cursor() as cur:
                query = """
                    SELECT
                        c.chunk_id,
                        c.document_id,
                        c.chunk_index,
                        c.section,
                        c.text,
                        d.filename,
                        d.file_type,
                        d.title,
                        d.metadata,
                        d.uploaded_at
                    FROM uploads.chunks c
                    JOIN uploads.documents d ON d.id = c.document_id
                    LEFT JOIN uploads.weaviate_sync ws ON ws.chunk_id = c.chunk_id
                    WHERE ws.chunk_id IS NULL
                    ORDER BY c.chunk_id
                    LIMIT %s
                """
                cur.execute(query, (limit,))
                rows = cur.fetchall()

                chunks = []
                for row in rows:
                    chunks.append({
                        'chunk_id': row[0],
                        'document_id': row[1],
                        'chunk_index': row[2],
                        'section': row[3],
                        'text': row[4],
                        'filename': row[5],
                        'file_type': row[6],
                        'title': row[7],
                        'metadata': row[8] or {},
                        'uploaded_at': row[9],
                    })

                logger.info(f"Fetched {len(chunks)} chunks to sync")
                return chunks

    except Exception as e:
        logger.error(f"Failed to fetch chunks: {e}")
        return []


# ---------- Embedder ----------

class UploadEmbedder:
    def __init__(self, model_name: str = EMBED_MODEL_NAME):
        self.model = SentenceTransformer(model_name)
        logger.info(f"Loaded embedding model: {model_name}")

    def embed_chunk(self, chunk: Dict[str, Any]) -> List[float]:
        """Generate embedding for chunk text."""
        text = chunk['text']
        vec = self.model.encode([text], normalize_embeddings=True)[0]
        return vec.tolist() if hasattr(vec, "tolist") else list(vec)


# ---------- Uploader ----------

def upload_to_weaviate(chunks: List[Dict[str, Any]], embedder: UploadEmbedder, batch_size: int = 100):
    """Upload chunks to Weaviate ClSciAI_Misc with embeddings."""
    if not chunks:
        logger.info("No chunks to upload")
        return

    client = weaviate.connect_to_local()

    try:
        ensure_misc_collection(client)

        uploaded_count = 0
        synced_ids = []

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            logger.info(f"Processing batch {i // batch_size + 1}/{(len(chunks) + batch_size - 1) // batch_size}")

            for chunk in batch:
                try:
                    # Generate embedding
                    vector = embedder.embed_chunk(chunk)

                    # Extract metadata
                    metadata = chunk.get('metadata', {})
                    author = metadata.get('author', '')
                    tags = metadata.get('tags', [])
                    uploaded_by = metadata.get('uploaded_by', 'unknown')

                    # Upload using unified misc module
                    obj_uuid = upload_misc_content(
                        client=client,
                        source='upload',
                        source_id=chunk['document_id'],
                        title=chunk['title'] or chunk['filename'],
                        text=chunk['text'],
                        embedding=vector,
                        chunk_index=chunk['chunk_index'],
                        origin_url=chunk['filename'],  # Use filename as origin
                        origin_name=chunk['filename'],
                        origin_type=chunk['file_type'],
                        section=chunk.get('section'),
                        tags=tags + ['upload', chunk['file_type']] if tags else ['upload', chunk['file_type']],
                        publication_date=chunk.get('uploaded_at'),
                    )

                    uploaded_count += 1
                    synced_ids.append(chunk['chunk_id'])
                    logger.debug(f"  Uploaded chunk {chunk['chunk_id']} -> {obj_uuid}")

                except Exception as e:
                    logger.error(f"Failed to upload chunk {chunk['chunk_id']}: {e}")
                    continue

        # Mark as synced
        if synced_ids:
            mark_as_synced(synced_ids)

        logger.info(f"Successfully uploaded {uploaded_count}/{len(chunks)} chunks to {MISC_COLLECTION}")

    finally:
        client.close()


def mark_as_synced(chunk_ids: List[int]):
    """Mark chunks as synced to Weaviate."""
    try:
        with dbh.connect() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO uploads.weaviate_sync (chunk_id, synced_at)
                    VALUES (%s, now())
                    ON CONFLICT (chunk_id) DO UPDATE SET synced_at = now()
                    """,
                    [(cid,) for cid in chunk_ids]
                )
            conn.commit()
            logger.info(f"Marked {len(chunk_ids)} chunks as synced")
    except Exception as e:
        logger.error(f"Failed to mark chunks as synced: {e}")


# ---------- Main ----------

def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Sync uploaded document chunks to Weaviate")
    parser.add_argument("--limit", type=int, default=1000, help="Max chunks to sync")
    parser.add_argument("--batch-size", type=int, default=100, help="Batch size")
    parser.add_argument("--create-schema-only", action="store_true", help="Only create schema")

    args = parser.parse_args()

    logger.info("="*60)
    logger.info("Uploads to Weaviate Sync")
    logger.info(f"Target collection: {MISC_COLLECTION}")
    logger.info("="*60)

    if args.create_schema_only:
        logger.info("Creating Weaviate schema only...")
        client = weaviate.connect_to_local()
        try:
            ensure_misc_collection(client)
            logger.info("Schema created successfully")
        finally:
            client.close()
        return

    # Fetch chunks
    logger.info("Fetching chunks to sync...")
    chunks = fetch_chunks_to_sync(limit=args.limit)

    if not chunks:
        logger.info("No new chunks to sync")
        return

    # Create embedder
    logger.info("Initializing embedder...")
    embedder = UploadEmbedder()

    # Upload
    logger.info("Uploading to Weaviate...")
    upload_to_weaviate(chunks, embedder, batch_size=args.batch_size)

    logger.info("Upload sync complete")


if __name__ == "__main__":
    main()