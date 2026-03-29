#!/usr/bin/env python3
"""
Compatibility shim — all logic lives in acquisition/misc_weaviate.py.
"""
import sys
from pathlib import Path

# Ensure the parent acquisition/ directory is importable
_acq_dir = str(Path(__file__).resolve().parent.parent)
if _acq_dir not in sys.path:
    sys.path.insert(0, _acq_dir)

from misc_weaviate_shared import (    # noqa: F401, E402
    MISC_COLLECTION,
    ensure_misc_collection,
    generate_misc_uuid,
    format_date_rfc3339,
    upload_misc_content,
    upload_misc_batch,
    delete_misc_by_source,
    get_misc_stats,
)
