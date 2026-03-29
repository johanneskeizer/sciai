#!/usr/bin/env python3
"""
misc_weaviate.py - Unified Weaviate module for ClSciAI_Misc collection

This collection stores non-scientific sources:
- Websites (PD news, foundations, clinical trials)
- Uploads (ad-hoc PDFs, personal notes)
- Future: datasheets, patient data

All sources share a common schema with 'source' property for filtering.

Usage:
    from misc_weaviate import ensure_misc_collection, upload_misc_content
    
    # Upload website content
    upload_misc_content(
        source='website',
        source_id=article_id,
        title='...',
        text='...',
        embedding=vector,
        origin_url='https://...',
        origin_name='Michael J. Fox Foundation',
        tags=['foundation', 'news']
    )
    
    # Upload user document
    upload_misc_content(
        source='upload',
        source_id=document_id,
        title='My notes.pdf',
        text='...',
        embedding=vector,
        tags=['personal', 'notes']
    )
"""

import os
import uuid
import logging
from datetime import datetime
from typing import List, Optional, Dict, Any

import weaviate
from weaviate.classes.config import Property, DataType, Configure

logger = logging.getLogger(__name__)

# Collection name
MISC_COLLECTION = "ClSciAI_Misc"


def ensure_misc_collection(client: weaviate.WeaviateClient) -> bool:
    """
    Create ClSciAI_Misc collection if it doesn't exist.
    
    Returns True if created, False if already exists.
    """
    if client.collections.exists(MISC_COLLECTION):
        logger.debug(f"Collection {MISC_COLLECTION} already exists")
        return False
    
    client.collections.create(
        name=MISC_COLLECTION,
        description="Non-scientific sources: websites, uploads, datasheets, patient data",
        vectorizer_config=Configure.Vectorizer.none(),
        properties=[
            # Core identity
            Property(name="chunk_id", data_type=DataType.INT,
                    description="Unique chunk ID within source"),
            Property(name="source_id", data_type=DataType.INT,
                    description="Source document/article ID (FK to PostgreSQL)"),
            Property(name="source", data_type=DataType.TEXT,
                    description="Source type: website, upload, datasheet, patient"),
            
            # Origin tracking
            Property(name="origin_url", data_type=DataType.TEXT,
                    description="Source URL (for websites) or file path"),
            Property(name="origin_name", data_type=DataType.TEXT,
                    description="Website name, filename, or source label"),
            Property(name="origin_type", data_type=DataType.TEXT,
                    description="Content type: news, foundation, clinical_trial, pdf, note"),
            
            # Content
            Property(name="title", data_type=DataType.TEXT,
                    description="Document or article title"),
            Property(name="text", data_type=DataType.TEXT,
                    description="Chunk text content"),
            Property(name="section", data_type=DataType.TEXT,
                    description="Section name if applicable"),
            Property(name="chunk_index", data_type=DataType.INT,
                    description="Chunk position within document"),
            Property(name="word_count", data_type=DataType.INT,
                    description="Word count of this chunk"),
            
            # Metadata
            Property(name="tags", data_type=DataType.TEXT_ARRAY,
                    description="Classification tags"),
            Property(name="publication_date", data_type=DataType.DATE,
                    description="Original publication date"),
            Property(name="created_at", data_type=DataType.DATE,
                    description="When added to system"),
            
            # For website sources
            Property(name="website_priority", data_type=DataType.INT,
                    description="Website priority (for websites only)"),
            
            # AI-enhanced fields (optional, for future use)
            Property(name="summary", data_type=DataType.TEXT,
                    description="AI-generated summary"),
            Property(name="key_points", data_type=DataType.TEXT_ARRAY,
                    description="AI-extracted key points"),
        ]
    )
    
    logger.info(f"Created Weaviate collection: {MISC_COLLECTION}")
    return True


def generate_misc_uuid(source: str, source_id: int, chunk_index: int = 0) -> uuid.UUID:
    """
    Generate stable UUID for misc content.
    
    Format: namespace-based UUID from "{source}:{source_id}:{chunk_index}"
    """
    unique_key = f"{source}:{source_id}:{chunk_index}"
    return uuid.uuid5(uuid.NAMESPACE_DNS, f"sciai_misc:{unique_key}")


def format_date_rfc3339(dt: Any) -> Optional[str]:
    """Convert date/datetime to RFC3339 format for Weaviate."""
    from datetime import date, datetime as dt_class
    
    if dt is None:
        return None
    
    # Handle date object (no time component) - convert to datetime at midnight
    if isinstance(dt, date) and not isinstance(dt, dt_class):
        return dt_class.combine(dt, dt_class.min.time()).isoformat() + 'Z'
    
    # Handle datetime object
    if isinstance(dt, dt_class):
        if dt.tzinfo is not None:
            return dt.replace(tzinfo=None).isoformat() + 'Z'
        return dt.isoformat() + 'Z'
    
    # String - check if it already has time component
    if isinstance(dt, str):
        if 'T' in dt:
            return dt if dt.endswith('Z') else dt + 'Z'
        else:
            # Date-only string like "2025-12-02" -> add time
            return dt + 'T00:00:00Z'
    
    return None


def upload_misc_content(
    client: weaviate.WeaviateClient,
    source: str,
    source_id: int,
    title: str,
    text: str,
    embedding: List[float],
    chunk_index: int = 0,
    origin_url: Optional[str] = None,
    origin_name: Optional[str] = None,
    origin_type: Optional[str] = None,
    section: Optional[str] = None,
    tags: Optional[List[str]] = None,
    publication_date: Any = None,
    website_priority: Optional[int] = None,
    summary: Optional[str] = None,
    key_points: Optional[List[str]] = None,
) -> uuid.UUID:
    """
    Upload content to ClSciAI_Misc collection.
    
    Args:
        client: Weaviate client
        source: Source type ('website', 'upload', 'datasheet', 'patient')
        source_id: ID from PostgreSQL (article_id, document_id, etc.)
        title: Document title
        text: Chunk text content
        embedding: Pre-computed embedding vector
        chunk_index: Position of chunk within document (default 0 for single-chunk)
        origin_url: Source URL or file path
        origin_name: Website name or filename
        origin_type: Content subtype (news, foundation, pdf, etc.)
        section: Section name if applicable
        tags: Classification tags
        publication_date: Original publication date
        website_priority: Priority for website sources
        summary: AI-generated summary
        key_points: AI-extracted key points
    
    Returns:
        UUID of inserted object
    """
    # Ensure collection exists
    ensure_misc_collection(client)
    
    collection = client.collections.get(MISC_COLLECTION)
    
    # Generate stable UUID
    obj_uuid = generate_misc_uuid(source, source_id, chunk_index)
    
    # Build properties
    properties = {
        "chunk_id": chunk_index,
        "source_id": source_id,
        "source": source,
        "origin_url": origin_url or "",
        "origin_name": origin_name or "",
        "origin_type": origin_type or "",
        "title": title,
        "text": text,
        "section": section or "",
        "chunk_index": chunk_index,
        "word_count": len(text.split()),
        "tags": tags or [],
        "publication_date": format_date_rfc3339(publication_date) or datetime.now().isoformat() + 'Z',
        "created_at": datetime.now().isoformat() + 'Z',
        "website_priority": website_priority or 0,
        "summary": summary or "",
        "key_points": key_points or [],
    }
    
    # Insert with vector
    collection.data.insert(
        uuid=obj_uuid,
        properties=properties,
        vector=embedding
    )
    
    return obj_uuid


def upload_misc_batch(
    client: weaviate.WeaviateClient,
    items: List[Dict[str, Any]],
) -> int:
    """
    Batch upload multiple items to ClSciAI_Misc.
    
    Each item should have keys matching upload_misc_content parameters.
    
    Returns count of successfully uploaded items.
    """
    ensure_misc_collection(client)
    collection = client.collections.get(MISC_COLLECTION)
    
    count = 0
    with collection.batch.dynamic() as batch:
        for item in items:
            try:
                obj_uuid = generate_misc_uuid(
                    item['source'],
                    item['source_id'],
                    item.get('chunk_index', 0)
                )
                
                text = item['text']
                properties = {
                    "chunk_id": item.get('chunk_index', 0),
                    "source_id": item['source_id'],
                    "source": item['source'],
                    "origin_url": item.get('origin_url', ''),
                    "origin_name": item.get('origin_name', ''),
                    "origin_type": item.get('origin_type', ''),
                    "title": item['title'],
                    "text": text,
                    "section": item.get('section', ''),
                    "chunk_index": item.get('chunk_index', 0),
                    "word_count": len(text.split()),
                    "tags": item.get('tags', []),
                    "publication_date": format_date_rfc3339(item.get('publication_date')) or datetime.now().isoformat() + 'Z',
                    "created_at": datetime.now().isoformat() + 'Z',
                    "website_priority": item.get('website_priority', 0),
                    "summary": item.get('summary', ''),
                    "key_points": item.get('key_points', []),
                }
                
                batch.add_object(
                    uuid=obj_uuid,
                    properties=properties,
                    vector=item['embedding']
                )
                count += 1
                
            except Exception as e:
                logger.warning(f"Failed to add item {item.get('source_id')}: {e}")
    
    return count


def delete_misc_by_source(
    client: weaviate.WeaviateClient,
    source: str,
    source_id: Optional[int] = None,
) -> int:
    """
    Delete objects from ClSciAI_Misc by source type and optionally source_id.
    
    Args:
        client: Weaviate client
        source: Source type to delete ('website', 'upload', etc.)
        source_id: Optional specific source_id to delete
    
    Returns count of deleted objects.
    """
    if not client.collections.exists(MISC_COLLECTION):
        return 0
    
    collection = client.collections.get(MISC_COLLECTION)
    
    from weaviate.classes.query import Filter
    
    if source_id is not None:
        filter_obj = Filter.by_property("source").equal(source) & \
                     Filter.by_property("source_id").equal(source_id)
    else:
        filter_obj = Filter.by_property("source").equal(source)
    
    result = collection.data.delete_many(where=filter_obj)
    
    deleted = result.successful if hasattr(result, 'successful') else 0
    logger.info(f"Deleted {deleted} objects from {MISC_COLLECTION} (source={source})")
    
    return deleted


def get_misc_stats(client: weaviate.WeaviateClient) -> Dict[str, Any]:
    """
    Get statistics for ClSciAI_Misc collection.
    
    Returns dict with total count and breakdown by source.
    """
    if not client.collections.exists(MISC_COLLECTION):
        return {"exists": False, "total": 0, "by_source": {}}
    
    collection = client.collections.get(MISC_COLLECTION)
    
    # Get total count
    agg = collection.aggregate.over_all(total_count=True)
    total = agg.total_count
    
    # Get count by source
    from weaviate.classes.query import Filter
    
    by_source = {}
    for source_type in ['website', 'upload', 'datasheet', 'patient']:
        try:
            agg = collection.aggregate.over_all(
                total_count=True,
                filters=Filter.by_property("source").equal(source_type)
            )
            if agg.total_count > 0:
                by_source[source_type] = agg.total_count
        except:
            pass
    
    return {
        "exists": True,
        "collection": MISC_COLLECTION,
        "total": total,
        "by_source": by_source
    }


# CLI for testing
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="ClSciAI_Misc collection management")
    parser.add_argument('--create', action='store_true', help='Create collection')
    parser.add_argument('--stats', action='store_true', help='Show statistics')
    parser.add_argument('--delete-source', type=str, help='Delete all objects with source type')
    args = parser.parse_args()
    
    client = weaviate.connect_to_local()
    
    try:
        if args.create:
            created = ensure_misc_collection(client)
            print(f"Collection created: {created}")
        
        if args.stats:
            stats = get_misc_stats(client)
            print(f"Collection: {stats.get('collection', 'N/A')}")
            print(f"Total vectors: {stats['total']}")
            print(f"By source:")
            for source, count in stats.get('by_source', {}).items():
                print(f"  {source}: {count}")
        
        if args.delete_source:
            deleted = delete_misc_by_source(client, args.delete_source)
            print(f"Deleted {deleted} objects with source={args.delete_source}")
    
    finally:
        client.close()