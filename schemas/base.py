"""
Base utilities for Weaviate schema management.
"""

from __future__ import annotations
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import weaviate

from weaviate.classes.config import Configure, DataType, Property


def create_collection_from_schema(
    client: weaviate.WeaviateClient, schema: dict[str, Any]
) -> None:
    """
    Create a Weaviate collection from schema definition.

    Args:
        client: Connected Weaviate v4 client
        schema: Schema dict with 'class_name', 'description', 'properties', etc.

    Example schema:
        {
            "class_name": "ClPA",
            "description": "Personal assistant chunks",
            "properties": [
                {"name": "text", "type": "text", "description": "Content"},
                {"name": "section", "type": "text[]", "description": "Categories"},
            ],
            "vectorizer": "none",
        }
    """
    class_name = schema["class_name"]
    description = schema.get("description", "")
    properties_defs = schema.get("properties", [])

    # Convert property definitions to Weaviate Property objects
    properties = []
    for prop in properties_defs:
        prop_name = prop["name"]
        prop_type = _map_data_type(prop["type"])
        prop_desc = prop.get("description", "")

        properties.append(
            Property(
                name=prop_name,
                data_type=prop_type,
                description=prop_desc,
            )
        )

    # Determine vectorizer (default: none - bring your own vectors)
    vectorizer = schema.get("vectorizer", "none")
    if vectorizer == "none":
        vectorizer_config = Configure.Vectorizer.none()
    else:
        # Could extend to support other vectorizers
        vectorizer_config = Configure.Vectorizer.none()

    # Create collection
    client.collections.create(
        name=class_name,
        description=description,
        properties=properties,
        vectorizer_config=vectorizer_config,
        vector_index_config=Configure.VectorIndex.hnsw(
            distance_metric="cosine",
        ),
    )


def _map_data_type(type_str: str) -> DataType:
    """
    Map schema type string to Weaviate DataType.

    Args:
        type_str: Type string like "text", "int", "text[]", "date"

    Returns:
        Weaviate DataType enum value
    """
    type_mapping = {
        "text": DataType.TEXT,
        "int": DataType.INT,
        "number": DataType.NUMBER,
        "bool": DataType.BOOL,
        "boolean": DataType.BOOL,
        "date": DataType.DATE,
        "text[]": DataType.TEXT_ARRAY,
        "int[]": DataType.INT_ARRAY,
        "number[]": DataType.NUMBER_ARRAY,
        "bool[]": DataType.BOOL_ARRAY,
    }

    data_type = type_mapping.get(type_str.lower())
    if not data_type:
        raise ValueError(
            f"Unknown data type: {type_str}. "
            f"Supported: {list(type_mapping.keys())}"
        )

    return data_type
