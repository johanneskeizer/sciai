#!/usr/bin/env python3
"""
pd_to_weaviate.py - Sync PD monitoring content from PostgreSQL to Weaviate
Channels PD website monitoring data into a dedicated Weaviate collection for semantic search.
"""
from _infra.config import load_settings
import os
import sys
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
import psycopg
from psycopg.rows import dict_row
from dotenv import load_dotenv, find_dotenv
from sentence_transformers import SentenceTransformer
import weaviate
from weaviate.classes.config import Property, DataType, Configure


from store import db as dbh

settings = load_settings()

# ---------- Configuration ----------
WEAVIATE_CLASS_PD = "ClSciAI_PDMonitoring"
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "pritamdeka/S-PubMedBert-MS-MARCO")

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("PD_Weaviate_Sync")


# ---------- Weaviate Schema Management ----------
def ensure_pd_schema(client: weaviate.WeaviateClient):
    """
    Create or update Weaviate collection for PD monitoring content.

    Schema includes:
    - content_id: Unique ID from PostgreSQL
    - content_hash: Hash for deduplication
    - website_name: Source website
    - website_type: Type (research, news, foundation, clinical_trials)
    - title: Article title
    - content_text: Article content/excerpt
    - full_url: Link to original article
    - publication_date: When published
    - scraped_at: When scraped
    - priority: Content priority (1-10)
    - summary: AI-generated summary (if available)
    - key_points: Extracted key points
    - text (for embedding): Combined title + content + summary
    """
    try:
        # Check if collection exists
        if client.collections.exists(WEAVIATE_CLASS_PD):
            logger.info(f"Collection {WEAVIATE_CLASS_PD} already exists")
            return

        # Create collection
        client.collections.create(
            name=WEAVIATE_CLASS_PD,
            description="Parkinson's Disease monitoring content from websites and sources",
            vectorizer_config=Configure.Vectorizer.none(),  # We provide our own vectors
            properties=[
                Property(name="content_id", data_type=DataType.INT),
                Property(name="content_hash", data_type=DataType.TEXT),
                Property(name="website_name", data_type=DataType.TEXT),
                Property(name="website_url", data_type=DataType.TEXT),
                Property(name="website_type", data_type=DataType.TEXT),  # research, news, foundation, clinical_trials
                Property(name="title", data_type=DataType.TEXT),
                Property(name="content_text", data_type=DataType.TEXT),
                Property(name="full_url", data_type=DataType.TEXT),
                Property(name="publication_date", data_type=DataType.DATE),
                Property(name="scraped_at", data_type=DataType.DATE),
                Property(name="priority", data_type=DataType.INT),
                Property(name="summary", data_type=DataType.TEXT),
                Property(name="key_points", data_type=DataType.TEXT_ARRAY),
                Property(name="topics", data_type=DataType.TEXT_ARRAY),
                Property(name="text", data_type=DataType.TEXT),  # Combined text for embedding
            ]
        )

        logger.info(f"Created Weaviate collection: {WEAVIATE_CLASS_PD}")

    except Exception as e:
        logger.error(f"Failed to create Weaviate schema: {e}")
        raise


# ---------- Content Fetcher ----------
def fetch_pd_content_from_db(limit: int = 1000, only_new: bool = True) -> List[Dict[str, Any]]:
    """
    Fetch PD monitoring content from PostgreSQL.

    Args:
        limit: Maximum number of items to fetch
        only_new: If True, only fetch content not yet in Weaviate

    Returns:
        List of content dictionaries
    """
    try:
        with dbh.connect() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                # Create tracking table if it doesn't exist
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS pd_monitoring.weaviate_sync (
                        content_hash TEXT PRIMARY KEY,
                        synced_at TIMESTAMPTZ NOT NULL DEFAULT now()
                    )
                """)

                if only_new:
                    # Only fetch content not yet synced
                    query = """
                        SELECT
                            wc.id as content_id,
                            wc.website_name,
                            wc.website_url,
                            wc.content_type as website_type,
                            wc.title,
                            wc.content_text,
                            wc.full_url,
                            wc.publication_date,
                            wc.scraped_at,
                            wc.content_hash,
                            wc.priority,
                            ad.summary,
                            ad.key_points,
                            ad.topics
                        FROM pd_monitoring.website_content wc
                        LEFT JOIN pd_monitoring.article_details ad ON ad.content_hash = wc.content_hash
                        LEFT JOIN pd_monitoring.weaviate_sync ws ON ws.content_hash = wc.content_hash
                        WHERE ws.content_hash IS NULL
                        ORDER BY wc.scraped_at DESC
                        LIMIT %s
                    """
                else:
                    # Fetch all content (for rebuilding)
                    query = """
                        SELECT
                            wc.id as content_id,
                            wc.website_name,
                            wc.website_url,
                            wc.content_type as website_type,
                            wc.title,
                            wc.content_text,
                            wc.full_url,
                            wc.publication_date,
                            wc.scraped_at,
                            wc.content_hash,
                            wc.priority,
                            ad.summary,
                            ad.key_points,
                            ad.topics
                        FROM pd_monitoring.website_content wc
                        LEFT JOIN pd_monitoring.article_details ad ON ad.content_hash = wc.content_hash
                        ORDER BY wc.scraped_at DESC
                        LIMIT %s
                    """

                cur.execute(query, (limit,))
                results = cur.fetchall()

                logger.info(f"Fetched {len(results)} PD content items from database")
                return results

    except Exception as e:
        logger.error(f"Failed to fetch PD content from database: {e}")
        return []


# ---------- Embedder ----------
class PDEmbedder:
    def __init__(self, model_name: str = EMBED_MODEL_NAME):
        self.model = SentenceTransformer(model_name)
        logger.info(f"Loaded embedding model: {model_name}")

    def embed_content(self, item: Dict[str, Any]) -> List[float]:
        """
        Create embedding from PD content.
        Combines title, content, and summary for rich semantic representation.
        """
        # Build combined text for embedding
        parts = []

        if item.get('title'):
            parts.append(f"Title: {item['title']}")

        if item.get('content_text'):
            parts.append(f"Content: {item['content_text']}")

        if item.get('summary'):
            parts.append(f"Summary: {item['summary']}")

        combined_text = "\n\n".join(parts)

        # Generate embedding
        vec = self.model.encode([combined_text], normalize_embeddings=True)[0]
        return vec.tolist() if hasattr(vec, "tolist") else list(vec)


# ---------- Weaviate Uploader ----------
def upload_to_weaviate(items: List[Dict[str, Any]], embedder: PDEmbedder, batch_size: int = 100):
    """
    Upload PD content to Weaviate with embeddings.

    Args:
        items: List of content items from PostgreSQL
        embedder: PDEmbedder instance
        batch_size: Number of items to upload per batch
    """
    if not items:
        logger.info("No items to upload")
        return

    client = weaviate.connect_to_local()

    try:
        # Ensure schema exists
        ensure_pd_schema(client)

        collection = client.collections.get(WEAVIATE_CLASS_PD)

        uploaded_count = 0
        synced_hashes = []

        for i in range(0, len(items), batch_size):
            batch = items[i:i + batch_size]

            logger.info(f"Processing batch {i // batch_size + 1}/{(len(items) + batch_size - 1) // batch_size}")

            for item in batch:
                try:
                    # Generate embedding
                    vector = embedder.embed_content(item)

                    # Prepare combined text
                    text_parts = []
                    if item.get('title'):
                        text_parts.append(item['title'])
                    if item.get('content_text'):
                        text_parts.append(item['content_text'])
                    if item.get('summary'):
                        text_parts.append(item['summary'])
                    combined_text = "\n\n".join(text_parts)

                    # Parse key_points and topics from JSONB
                    key_points = []
                    if item.get('key_points'):
                        if isinstance(item['key_points'], str):
                            try:
                                key_points = json.loads(item['key_points'])
                            except:
                                pass
                        elif isinstance(item['key_points'], list):
                            key_points = item['key_points']

                    topics = []
                    if item.get('topics'):
                        if isinstance(item['topics'], str):
                            try:
                                topics = json.loads(item['topics'])
                            except:
                                pass
                        elif isinstance(item['topics'], list):
                            topics = item['topics']

                    # Prepare properties with RFC3339 formatted dates
                    # Convert date to datetime with timezone for RFC3339 format
                    pub_date = item.get('publication_date')
                    if pub_date:
                        if hasattr(pub_date, 'hour'):  # Already datetime
                            pub_date_str = pub_date.replace(tzinfo=None).isoformat() + 'Z'
                        else:  # Just date
                            pub_date_str = datetime.combine(pub_date, datetime.min.time()).isoformat() + 'Z'
                    else:
                        pub_date_str = datetime.now().isoformat() + 'Z'

                    scraped = item.get('scraped_at')
                    if scraped:
                        if hasattr(scraped, 'hour'):
                            scraped_str = scraped.replace(tzinfo=None).isoformat() + 'Z'
                        else:
                            scraped_str = datetime.combine(scraped, datetime.min.time()).isoformat() + 'Z'
                    else:
                        scraped_str = datetime.now().isoformat() + 'Z'

                    properties = {
                        "content_id": item['content_id'],
                        "content_hash": item['content_hash'],
                        "website_name": item['website_name'],
                        "website_url": item['website_url'],
                        "website_type": item['website_type'] or "news",
                        "title": item['title'] or "",
                        "content_text": item['content_text'] or "",
                        "full_url": item['full_url'] or item['website_url'],
                        "publication_date": pub_date_str,
                        "scraped_at": scraped_str,
                        "priority": item.get('priority', 5),
                        "summary": item.get('summary') or "",
                        "key_points": key_points,
                        "topics": topics,
                        "text": combined_text,
                    }

                    # Generate stable UUID from content_hash
                    import uuid
                    stable_uuid = uuid.uuid5(uuid.NAMESPACE_DNS, f"pd_monitoring:{item['content_hash']}")

                    # Insert into Weaviate
                    collection.data.insert(
                        uuid=stable_uuid,
                        properties=properties,
                        vector=vector
                    )

                    uploaded_count += 1
                    synced_hashes.append(item['content_hash'])

                except Exception as e:
                    logger.error(f"Failed to upload item '{item.get('title', 'unknown')[:50]}': {e}")
                    continue

        # Mark as synced in PostgreSQL
        if synced_hashes:
            mark_as_synced(synced_hashes)

        logger.info(f"Successfully uploaded {uploaded_count}/{len(items)} items to Weaviate")

    finally:
        client.close()


def mark_as_synced(content_hashes: List[str]):
    """Mark content as synced to Weaviate in PostgreSQL"""
    try:
        with dbh.connect() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO pd_monitoring.weaviate_sync (content_hash, synced_at)
                    VALUES (%s, now())
                    ON CONFLICT (content_hash) DO UPDATE SET synced_at = now()
                    """,
                    [(h,) for h in content_hashes]
                )
                conn.commit()
                logger.info(f"Marked {len(content_hashes)} items as synced")
    except Exception as e:
        logger.error(f"Failed to mark items as synced: {e}")


# ---------- Main Execution ----------
def main():
    """Main entry point for PD to Weaviate sync"""
    import argparse

    parser = argparse.ArgumentParser(description="Sync PD monitoring content to Weaviate")
    parser.add_argument("--limit", type=int, default=1000, help="Maximum items to sync")
    parser.add_argument("--batch-size", type=int, default=100, help="Batch size for uploads")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild entire collection (fetch all content)")
    parser.add_argument("--create-schema-only", action="store_true", help="Only create Weaviate schema and exit")

    args = parser.parse_args()

    if args.create_schema_only:
        logger.info("Creating Weaviate schema only...")
        client = weaviate.connect_to_local()
        try:
            ensure_pd_schema(client)
            logger.info("Schema created successfully")
        finally:
            client.close()
        return

    # Fetch content from PostgreSQL
    logger.info(f"Fetching PD content from database (rebuild={args.rebuild})...")
    items = fetch_pd_content_from_db(limit=args.limit, only_new=not args.rebuild)

    if not items:
        logger.info("No new content to sync")
        return

    # Create embedder
    logger.info("Initializing embedder...")
    embedder = PDEmbedder()

    # Upload to Weaviate
    logger.info("Uploading to Weaviate...")
    upload_to_weaviate(items, embedder, batch_size=args.batch_size)

    logger.info("PD to Weaviate sync complete")


if __name__ == "__main__":
    main()
