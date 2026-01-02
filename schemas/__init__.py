"""
Weaviate schema definitions for all applications.

Architecture:
- PA: 1 collection (ClPA) - unified personal assistant content
- SciAI: 2 collections (ClSciAI_Papers, ClSciAI_Web) - different data lifecycles
- DionBot: 1 collection (ClDionBot) - food/wine knowledge base
- Total: 4 collections with clean separation

Usage:
    from appstack.schemas import get_schema, ensure_all_schemas

    # Get schema for specific app/collection
    schema = get_schema("pa", "chunk")

    # Ensure all schemas exist in Weaviate
    with weav.connect() as client:
        ensure_all_schemas(client)
"""

from __future__ import annotations
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import weaviate

from .pa import PA_SCHEMAS
from .sciai import SCIAI_SCHEMAS
from .dionbot import DIONBOT_SCHEMAS

# Registry of all application schemas
ALL_SCHEMAS = {
    "pa": PA_SCHEMAS,
    "sciai": SCIAI_SCHEMAS,
    "dionbot": DIONBOT_SCHEMAS,
}

AppName = Literal["pa", "sciai", "dionbot"]
CollectionType = Literal["chunk", "meta", "papers", "web"]


def get_schema(app: AppName, collection_type: CollectionType) -> dict:
    """
    Get schema definition for specific app and collection type.

    Args:
        app: Application name (pa, sciai, dionbot)
        collection_type: Type of collection (chunk, meta, papers, web)

    Returns:
        Schema definition dict with class name and properties

    Raises:
        KeyError: If app or collection_type not found

    Examples:
        >>> schema = get_schema("pa", "chunk")
        >>> schema["class_name"]
        'ClPA'
    """
    app_schemas = ALL_SCHEMAS.get(app)
    if not app_schemas:
        raise KeyError(f"Unknown app: {app}. Available: {list(ALL_SCHEMAS.keys())}")

    schema = app_schemas.get(collection_type)
    if not schema:
        available = list(app_schemas.keys())
        raise KeyError(
            f"Unknown collection type '{collection_type}' for app '{app}'. "
            f"Available: {available}"
        )

    return schema


def get_collection_name(app: AppName, collection_type: CollectionType) -> str:
    """
    Get Weaviate collection name for app and type.

    Args:
        app: Application name
        collection_type: Type of collection

    Returns:
        Weaviate collection class name (e.g., "ClPA", "ClSciAI_Papers")
    """
    schema = get_schema(app, collection_type)
    return schema["class_name"]


def ensure_all_schemas(client: weaviate.WeaviateClient) -> dict[str, list[str]]:
    """
    Ensure all application schemas exist in Weaviate.
    Creates missing collections, skips existing ones.

    Args:
        client: Connected Weaviate v4 client

    Returns:
        Dictionary mapping app names to list of created collection names

    Example:
        >>> from appstack.store import weav
        >>> with weav.connect() as client:
        ...     created = ensure_all_schemas(client)
        ...     print(f"Created: {created}")
    """
    from .base import create_collection_from_schema

    existing = {c.name for c in client.collections.list_all()}
    created: dict[str, list[str]] = {}

    for app_name, schemas in ALL_SCHEMAS.items():
        created[app_name] = []
        for collection_type, schema in schemas.items():
            class_name = schema["class_name"]
            if class_name not in existing:
                create_collection_from_schema(client, schema)
                created[app_name].append(class_name)
                print(f"✅ Created {class_name} for {app_name}/{collection_type}")
            else:
                print(f"⏭️  Skipped {class_name} (already exists)")

    return created


def ensure_app_schema(client: weaviate.WeaviateClient, app: AppName) -> list[str]:
    """
    Ensure schemas for specific application exist.

    Args:
        client: Connected Weaviate v4 client
        app: Application name

    Returns:
        List of created collection names
    """
    from .base import create_collection_from_schema

    existing = {c.name for c in client.collections.list_all()}
    created: list[str] = []

    app_schemas = ALL_SCHEMAS.get(app)
    if not app_schemas:
        raise KeyError(f"Unknown app: {app}")

    for collection_type, schema in app_schemas.items():
        class_name = schema["class_name"]
        if class_name not in existing:
            create_collection_from_schema(client, schema)
            created.append(class_name)
            print(f"✅ Created {class_name} for {app}/{collection_type}")

    return created


__all__ = [
    "get_schema",
    "get_collection_name",
    "ensure_all_schemas",
    "ensure_app_schema",
    "PA_SCHEMAS",
    "SCIAI_SCHEMAS",
    "DIONBOT_SCHEMAS",
    "ALL_SCHEMAS",
]
