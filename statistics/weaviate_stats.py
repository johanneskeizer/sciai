#!/usr/bin/env python3
"""
Weaviate statistics for SciAI collections.
Displays number of vectors and storage usage for both Metadata and Fulltext collections.

ARCHITECTURE:
- ClSciAI_Metadata: ONE vector per paper (title + abstract + MeSH)
- ClSciAI_Fulltext: MULTIPLE chunks per paper (fulltext content)

Usage:
    python weaviate_stats.py              # Show both collections
    python weaviate_stats.py --metadata   # Show only metadata collection
    python weaviate_stats.py --fulltext   # Show only fulltext collection
    python weaviate_stats.py --json       # Output as JSON
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional
import json


from store import weav as weav_store

# Collection names from environment or defaults
METADATA_COLLECTION = os.getenv("WEAVIATE_CLASS_SCIAI_METADATA", "ClSciAI_Metadata")
FULLTEXT_COLLECTION = os.getenv("WEAVIATE_CLASS_SCIAI_FULLTEXT", "ClSciAI_Fulltext")

# Legacy fallback
LEGACY_COLLECTION = os.getenv("WEAVIATE_CLASS_SCIAI", "ClSciAI_Papers")


def get_collection_stats(client, class_name: str) -> Dict[str, Any]:
    """
    Get statistics for a Weaviate collection.

    Args:
        client: Weaviate client
        class_name: Name of the collection/class

    Returns:
        Dictionary with statistics
    """
    if not client.collections.exists(class_name):
        return {
            "collection_name": class_name,
            "exists": False,
            "total_objects": 0,
            "properties": [],
            "error": "Collection does not exist"
        }

    try:
        collection = client.collections.get(class_name)

        # Get aggregate count
        agg_result = collection.aggregate.over_all(total_count=True)
        total_objects = agg_result.total_count

        # Get collection config
        config = collection.config.get()

        # Get property names and types
        properties = []
        if config.properties:
            for p in config.properties:
                properties.append({
                    "name": p.name,
                    "data_type": str(p.data_type) if p.data_type else "unknown",
                    "filterable": getattr(p, 'index_filterable', False),
                    "searchable": getattr(p, 'index_searchable', False),
                })

        # Get vector index config
        vector_config = {}
        if config.vector_config:
            for vector_name, vector_cfg in config.vector_config.items():
                vector_config[vector_name] = {
                    "vectorizer": str(vector_cfg.vectorizer) if vector_cfg.vectorizer else "none",
                }
                if hasattr(vector_cfg, 'vector_index_config') and vector_cfg.vector_index_config:
                    vic = vector_cfg.vector_index_config
                    vector_config[vector_name]["distance"] = str(getattr(vic, 'distance_metric', 'unknown'))
                    vector_config[vector_name]["ef_construction"] = getattr(vic, 'ef_construction', None)
                    vector_config[vector_name]["max_connections"] = getattr(vic, 'max_connections', None)

        stats = {
            "collection_name": class_name,
            "exists": True,
            "total_objects": total_objects,
            "properties": properties,
            "property_names": [p["name"] for p in properties],
            "vector_config": vector_config,
            "replication_factor": config.replication_config.factor if config.replication_config else 1,
        }

        return stats

    except Exception as e:
        return {
            "collection_name": class_name,
            "exists": True,
            "total_objects": 0,
            "error": str(e)
        }


def format_bytes(bytes_val: int) -> str:
    """Format bytes into human-readable string."""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if bytes_val < 1024.0:
            return f"{bytes_val:.2f} {unit}"
        bytes_val /= 1024.0
    return f"{bytes_val:.2f} PB"


def estimate_storage_size(total_objects: int, vector_dim: int = 768, avg_text_size: int = 500) -> Dict[str, Any]:
    """
    Estimate storage size for vectors.

    Args:
        total_objects: Number of vectors
        vector_dim: Dimension of each vector (default 768 for S-PubMedBert)
        avg_text_size: Average text size per object in bytes

    Returns:
        Dictionary with size estimates
    """
    # Each float32 is 4 bytes
    bytes_per_vector = vector_dim * 4

    # Vector data
    vector_storage = total_objects * bytes_per_vector

    # Estimate index overhead (HNSW typically 20-30% overhead)
    index_overhead = int(vector_storage * 0.25)

    # Estimate metadata/text storage
    metadata_storage = total_objects * avg_text_size

    total_estimated = vector_storage + index_overhead + metadata_storage

    return {
        "vector_data": vector_storage,
        "vector_data_formatted": format_bytes(vector_storage),
        "index_overhead": index_overhead,
        "index_overhead_formatted": format_bytes(index_overhead),
        "metadata": metadata_storage,
        "metadata_formatted": format_bytes(metadata_storage),
        "total_estimated": total_estimated,
        "total_estimated_formatted": format_bytes(total_estimated),
    }


def get_all_stats() -> Dict[str, Any]:
    """
    Get statistics for all SciAI collections.

    Returns:
        Dictionary with stats for metadata, fulltext, and combined summary
    """
    client = weav_store.connect()

    try:
        # Get stats for both collections
        metadata_stats = get_collection_stats(client, METADATA_COLLECTION)
        fulltext_stats = get_collection_stats(client, FULLTEXT_COLLECTION)

        # Check for legacy collection
        legacy_stats = None
        if client.collections.exists(LEGACY_COLLECTION) and LEGACY_COLLECTION not in [METADATA_COLLECTION, FULLTEXT_COLLECTION]:
            legacy_stats = get_collection_stats(client, LEGACY_COLLECTION)

        # Vector dimension
        vector_dim = int(os.getenv("EMBEDDING_MODEL_DIM", "768"))

        # Add storage estimates
        if metadata_stats.get("exists"):
            # Metadata has larger text (abstracts ~2000 bytes average)
            metadata_stats["storage"] = estimate_storage_size(
                metadata_stats["total_objects"], vector_dim, avg_text_size=2500
            )

        if fulltext_stats.get("exists"):
            # Fulltext chunks are smaller (~500 bytes average)
            fulltext_stats["storage"] = estimate_storage_size(
                fulltext_stats["total_objects"], vector_dim, avg_text_size=600
            )

        # Combined summary
        total_vectors = (
            metadata_stats.get("total_objects", 0) +
            fulltext_stats.get("total_objects", 0)
        )

        total_storage = 0
        if metadata_stats.get("storage"):
            total_storage += metadata_stats["storage"]["total_estimated"]
        if fulltext_stats.get("storage"):
            total_storage += fulltext_stats["storage"]["total_estimated"]

        result = {
            "metadata": metadata_stats,
            "fulltext": fulltext_stats,
            "summary": {
                "total_vectors": total_vectors,
                "total_storage_estimated": total_storage,
                "total_storage_formatted": format_bytes(total_storage),
                "vector_dimension": vector_dim,
                "collections_found": sum([
                    1 for s in [metadata_stats, fulltext_stats]
                    if s.get("exists")
                ]),
            }
        }

        if legacy_stats:
            result["legacy"] = legacy_stats

        return result

    finally:
        client.close()


def print_collection_stats(stats: Dict[str, Any], verbose: bool = False):
    """Print formatted statistics for a single collection."""
    name = stats.get("collection_name", "Unknown")

    if not stats.get("exists"):
        print(f"\n  {name}: NOT FOUND")
        return

    total = stats.get("total_objects", 0)
    print(f"\n  {name}")
    print(f"  {'─' * 50}")
    print(f"    Vectors:           {total:,}")

    if stats.get("storage"):
        storage = stats["storage"]
        print(f"    Est. Storage:      {storage['total_estimated_formatted']}")
        if verbose:
            print(f"      Vector data:     {storage['vector_data_formatted']}")
            print(f"      Index overhead:  {storage['index_overhead_formatted']}")
            print(f"      Metadata:        {storage['metadata_formatted']}")

    if verbose and stats.get("property_names"):
        props = stats["property_names"]
        print(f"    Properties ({len(props)}):  {', '.join(props[:5])}")
        if len(props) > 5:
            print(f"                       ... and {len(props) - 5} more")


def print_all_stats(verbose: bool = False):
    """Print formatted statistics for all collections."""
    all_stats = get_all_stats()

    print("\n" + "=" * 60)
    print("SciAI Weaviate Collections")
    print("=" * 60)

    # Metadata collection
    print("\n📄 METADATA COLLECTION (ONE vector per paper)")
    print_collection_stats(all_stats["metadata"], verbose)

    # Fulltext collection
    print("\n📚 FULLTEXT COLLECTION (MANY chunks per paper)")
    print_collection_stats(all_stats["fulltext"], verbose)

    # Legacy collection if exists
    if all_stats.get("legacy"):
        print("\n⚠️  LEGACY COLLECTION (should be deleted)")
        print_collection_stats(all_stats["legacy"], verbose)

    # Summary
    summary = all_stats["summary"]
    print("\n" + "─" * 60)
    print("SUMMARY")
    print("─" * 60)
    print(f"  Total Vectors:       {summary['total_vectors']:,}")
    print(f"  Total Est. Storage:  {summary['total_storage_formatted']}")
    print(f"  Vector Dimension:    {summary['vector_dimension']}")
    print(f"  Collections Active:  {summary['collections_found']}")

    print("\n" + "=" * 60 + "\n")


def print_single_collection(collection_type: str, verbose: bool = False):
    """Print stats for a single collection by type."""
    client = weav_store.connect()

    try:
        if collection_type == "metadata":
            class_name = METADATA_COLLECTION
            label = "METADATA"
        elif collection_type == "fulltext":
            class_name = FULLTEXT_COLLECTION
            label = "FULLTEXT"
        else:
            class_name = collection_type
            label = collection_type.upper()

        stats = get_collection_stats(client, class_name)
        vector_dim = int(os.getenv("EMBEDDING_MODEL_DIM", "768"))

        if stats.get("exists"):
            avg_text = 2500 if collection_type == "metadata" else 600
            stats["storage"] = estimate_storage_size(
                stats["total_objects"], vector_dim, avg_text_size=avg_text
            )

        print("\n" + "=" * 60)
        print(f"Weaviate Collection: {label}")
        print("=" * 60)
        print_collection_stats(stats, verbose)
        print("=" * 60 + "\n")

    finally:
        client.close()


def get_stats_dict(collection_type: Optional[str] = None) -> Dict[str, Any]:
    """
    Get statistics as a dictionary (for programmatic use).

    Args:
        collection_type: "metadata", "fulltext", or None for all

    Returns:
        Dictionary with statistics
    """
    if collection_type is None:
        return get_all_stats()

    client = weav_store.connect()
    try:
        if collection_type == "metadata":
            class_name = METADATA_COLLECTION
        elif collection_type == "fulltext":
            class_name = FULLTEXT_COLLECTION
        else:
            class_name = collection_type

        stats = get_collection_stats(client, class_name)
        vector_dim = int(os.getenv("EMBEDDING_MODEL_DIM", "768"))

        if stats.get("exists"):
            avg_text = 2500 if collection_type == "metadata" else 600
            stats["storage"] = estimate_storage_size(
                stats["total_objects"], vector_dim, avg_text_size=avg_text
            )
            stats["vector_dimension"] = vector_dim

        return stats

    finally:
        client.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Get Weaviate collection statistics for SciAI"
    )
    parser.add_argument(
        "--metadata", "-m",
        action="store_true",
        help="Show only ClSciAI_Metadata collection"
    )
    parser.add_argument(
        "--fulltext", "-f",
        action="store_true",
        help="Show only ClSciAI_Fulltext collection"
    )
    parser.add_argument(
        "--class", "-c",
        dest="class_name",
        help="Show specific collection by name"
    )
    parser.add_argument(
        "--json", "-j",
        action="store_true",
        help="Output as JSON instead of formatted text"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show detailed information"
    )

    args = parser.parse_args()

    # Determine what to show
    if args.json:
        if args.metadata:
            stats = get_stats_dict("metadata")
        elif args.fulltext:
            stats = get_stats_dict("fulltext")
        elif args.class_name:
            stats = get_stats_dict(args.class_name)
        else:
            stats = get_stats_dict()
        print(json.dumps(stats, indent=2, default=str))
    else:
        if args.metadata:
            print_single_collection("metadata", args.verbose)
        elif args.fulltext:
            print_single_collection("fulltext", args.verbose)
        elif args.class_name:
            print_single_collection(args.class_name, args.verbose)
        else:
            print_all_stats(args.verbose)