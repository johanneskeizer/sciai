# SciAI database access layer
# Moved from appstack/store/db.py - this is SciAI-specific code

from .db import (
    connect,
    count_files_by_status,
    count_files_by_content_type,
    select_for_upload,
    ensure_weav_synced_flag,
    select_chunks_missing_embeddings,
    insert_chunks,
    insert_embeddings,
    mark_synced,
    verify_vector_in_weaviate,
    get_file_statistics,
)

__all__ = [
    "connect",
    "count_files_by_status",
    "count_files_by_content_type",
    "select_for_upload",
    "ensure_weav_synced_flag",
    "select_chunks_missing_embeddings",
    "insert_chunks",
    "insert_embeddings",
    "mark_synced",
    "verify_vector_in_weaviate",
    "get_file_statistics",
]