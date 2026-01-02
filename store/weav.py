from __future__ import annotations
import logging
import os
import uuid
import weaviate
from weaviate import auth as weav_auth
from weaviate.classes.config import Configure, DataType, Property
from weaviate.classes.data import DataObject

"""
store/weav.py — Weaviate v4 helpers

Modern Weaviate v4 client with schema management.
Supports 4 collections across 3 applications:
- PA: ClPA (personal assistant content)
- SciAI: ClSciAI_Papers, ClSciAI_Web (scientific literature)
- DionBot: ClDionBot (food/wine knowledge)
"""

NAMESPACE = uuid.UUID(os.getenv("NAMESPACE_UUID", "d8c77d68-f2d1-4e9b-9a0b-3f4f3c1f3a50"))


def stable_uuid(paper_id: int, chunk_id: int) -> str:
    """Generate deterministic UUID from paper_id and chunk_id."""
    return str(uuid.uuid5(NAMESPACE, f"{paper_id}:{chunk_id}"))

def connect() -> weaviate.WeaviateClient:
    """
    Connect to Weaviate using v4 client.

    Environment variables:
        WEAVIATE_HOST: Host address (default: 127.0.0.1)
        WEAVIATE_HTTP_PORT: HTTP port (default: 8080)
        WEAVIATE_GRPC_PORT: gRPC port (default: 50051)
        WEAVIATE_HTTP_SECURE: Use HTTPS (default: 0)
        WEAVIATE_GRPC_SECURE: Use gRPC secure (default: 0)
        WEAVIATE_API_KEY: API key for authentication (optional)

    Returns:
        Connected Weaviate v4 client (context manager enabled)

    Example:
        >>> with connect() as client:
        ...     collections = client.collections.list_all()
    """
    host = os.getenv("WEAVIATE_HOST", "127.0.0.1")
    http_port = int(os.getenv("WEAVIATE_HTTP_PORT", "8080"))
    grpc_port = int(os.getenv("WEAVIATE_GRPC_PORT", "50051"))
    http_secure = bool(int(os.getenv("WEAVIATE_HTTP_SECURE", "0")))
    grpc_secure = bool(int(os.getenv("WEAVIATE_GRPC_SECURE", "0")))
    api_key = os.getenv("WEAVIATE_API_KEY")
    auth = weav_auth.AuthApiKey(api_key=api_key) if api_key else None

    client = weaviate.connect_to_custom(
        http_host=host, http_port=http_port, http_secure=http_secure,
        grpc_host=host, grpc_port=grpc_port, grpc_secure=grpc_secure,
        auth_credentials=auth,
    )
    return client

def ensure_schema(client, class_name: str = "PaperChunk"):
    existing = {c.name if hasattr(c, "name") else c for c in client.collections.list_all()}  # v4.17
    if class_name in existing:
        return
    client.collections.create(
        class_name,
        vectorizer_config=Configure.Vectorizer.none(),
        properties=[
            Property(name="paper_id",  data_type=DataType.INT),
            Property(name="pmid",      data_type=DataType.TEXT),
            Property(name="chunk_id",  data_type=DataType.INT),
            Property(name="text",      data_type=DataType.TEXT),
        ],
        vector_index_config=Configure.VectorIndex.hnsw(),
    )

def insert_many(collection, objects: list[dict]):
    """
    objects: [{"uuid": str, "properties": {...}, "vector": [...]}, ...]
    """
    # ensure JSON-safe floats
    safe: list[DataObject] = []
    for o in objects:
        v = [float(x) for x in o["vector"]]
        safe.append(
            DataObject(
                uuid=o["uuid"],
                properties=o["properties"],
                vector=v,
            )
        )
    collection.data.insert_many(safe)





logger = logging.getLogger(__name__)


# NOTE: Legacy WeavStore class has been removed.
# It used Weaviate v3 client and SciAI-specific assumptions.
# Use the modern v4 helpers below instead:
# - connect() for client connection
# - get_collection() for accessing collections
# - insert_many() for batch inserts
# - ensure_app_collections() for schema management


# ============================================================================
# Modern v4 helpers for collection management
# ============================================================================


def get_collection(
    client: weaviate.WeaviateClient, app: str, collection_type: str = "chunk"
):
    """
    Get Weaviate collection for specific app and type.

    Args:
        client: Connected Weaviate v4 client
        app: Application name (pa, sciai, dionbot)
        collection_type: Collection type (chunk, papers, web, meta)

    Returns:
        Weaviate collection object

    Raises:
        ValueError: If collection doesn't exist

    Example:
        >>> with connect() as client:
        ...     collection = get_collection(client, "pa", "chunk")
        ...     results = collection.query.near_text("health")
    """
    try:
        from schemas import get_collection_name
    except ImportError:
        raise ImportError(
            "schemas not available. "
            "Ensure schemas package is properly installed."
        )

    collection_name = get_collection_name(app, collection_type)

    try:
        return client.collections.get(collection_name)
    except Exception as e:
        available = [c.name for c in client.collections.list_all()]
        raise ValueError(
            f"Collection '{collection_name}' not found. "
            f"Available: {available}. "
            f"Run ensure_all_schemas() to create missing collections."
        ) from e


def ensure_app_collections(client: weaviate.WeaviateClient, app: str) -> list[str]:
    """
    Ensure all collections for specific app exist in Weaviate.

    Args:
        client: Connected Weaviate v4 client
        app: Application name (pa, sciai, dionbot)

    Returns:
        List of created collection names (empty if all existed)

    Example:
        >>> with connect() as client:
        ...     created = ensure_app_collections(client, "pa")
        ...     if created:
        ...         print(f"Created: {created}")
    """
    try:
        from schemas import ensure_app_schema
    except ImportError:
        raise ImportError(
            "schemas not available. "
            "Ensure schemas package is properly installed."
        )

    return ensure_app_schema(client, app)
