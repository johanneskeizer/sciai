"""
DionBot Weaviate schemas.

Collection: ClDionBot
Purpose: Food, wine, and culinary knowledge base
Content: Wine knowledge, food pairings, recipes, culinary techniques
Lifecycle: Curated knowledge base, grows over time
"""

DIONBOT_SCHEMAS = {
    "chunk": {
        "class_name": "ClDionBot",
        "description": "DionBot food and wine knowledge chunks with embeddings",
        "vectorizer": "none",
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
                "name": "category",
                "type": "text",
                "description": "Content category: wine, food, pairing, technique, recipe",
            },
            {
                "name": "subcategory",
                "type": "text[]",
                "description": "Subcategories (e.g., ['red_wine', 'bordeaux'], ['italian', 'pasta'])",
            },
            {
                "name": "source_type",
                "type": "text",
                "description": "Source type: book, article, database, expert_knowledge",
            },
            {
                "name": "source_id",
                "type": "text",
                "description": "Original source identifier",
            },
            {
                "name": "title",
                "type": "text",
                "description": "Content title or heading",
            },
            {
                "name": "region",
                "type": "text",
                "description": "Geographic region (for wine/cuisine)",
            },
            {
                "name": "vintage",
                "type": "int",
                "description": "Vintage year (for wine-specific content)",
            },
            {
                "name": "rating",
                "type": "number",
                "description": "Quality rating or score",
            },
            {
                "name": "tags",
                "type": "text[]",
                "description": "Searchable tags",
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

# Collection name constant
COLLECTION_DIONBOT = "ClDionBot"

__all__ = ["DIONBOT_SCHEMAS", "COLLECTION_DIONBOT"]
