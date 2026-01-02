"""
PA (Personal Assistant) Weaviate schemas.

Collection: ClPA
Purpose: Unified personal content repository
Content: Documents, notes, health records, financial data, RSS feeds, web clips
Lifecycle: Long-term persistent storage, user manages deletions
"""

PA_SCHEMAS = {
    "chunk": {
        "class_name": "ClPA",
        "description": "Personal Assistant content chunks with embeddings",
        "vectorizer": "none",  # Bring your own vectors
        "properties": [
            {
                "name": "chunk_id",
                "type": "int",
                "description": "Unique chunk identifier",
            },
            {
                "name": "text",
                "type": "text",
                "description": "Chunk text content",
            },
            {
                "name": "section",
                "type": "text[]",
                "description": "Content categories (e.g., ['health'], ['finances', 'investments'])",
            },
            {
                "name": "source_type",
                "type": "text",
                "description": "Source type: document, note, health_record, rss, web_clip",
            },
            {
                "name": "source_id",
                "type": "text",
                "description": "Original source identifier (file path, URL, record ID)",
            },
            {
                "name": "date",
                "type": "date",
                "description": "Content date (RFC3339 format)",
            },
            {
                "name": "title",
                "type": "text",
                "description": "Content title or heading",
            },
            {
                "name": "metadata",
                "type": "text",
                "description": "JSON string with additional metadata",
            },
            {
                "name": "token_len",
                "type": "int",
                "description": "Approximate token count",
            },
        ],
    }
}

# Collection name constant for easy import
COLLECTION_PA = "ClPA"

__all__ = ["PA_SCHEMAS", "COLLECTION_PA"]
