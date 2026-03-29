#!/usr/bin/env bash
#
# run_full_mdmng_pipeline.sh - Complete metadata management pipeline
#
# This script runs the full MDMng pipeline:
# 1. Metadata vectorization (papers → ClSciAI_Metadata)
# 2. Author normalization
# 3. MeSH term normalization
# 4. Display summary statistics
#
# NOTE: Fulltext upload to ClSciAI_Fulltext is handled separately by runner.py
#
# Usage:
#   ./run_full_mdmng_pipeline.sh
#   ./run_full_mdmng_pipeline.sh --skip-metadata
#   ./run_full_mdmng_pipeline.sh --skip-authors
#   ./run_full_mdmng_pipeline.sh --limit 5000

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/ai/sciai/.venv/bin/python}"
LOG_FILE="${LOG_FILE:-/tmp/mdmng_pipeline_$(date +%Y%m%d_%H%M%S).log}"


SKIP_METADATA=false
SKIP_AUTHORS=false
SKIP_MESH=false
METADATA_LIMIT=10000
AUTHOR_BATCHES=100

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --skip-metadata)
            SKIP_METADATA=true
            shift
            ;;
        --skip-authors)
            SKIP_AUTHORS=true
            shift
            ;;
        --skip-mesh)
            SKIP_MESH=true
            shift
            ;;
        --limit)
            METADATA_LIMIT="$2"
            shift 2
            ;;
        --author-batches)
            AUTHOR_BATCHES="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--skip-metadata] [--skip-authors] [--skip-mesh] [--limit N] [--author-batches N]"
            exit 1
            ;;
    esac
done

echo "==============================================="
echo "SciAI Metadata Management Pipeline - $(date)"
echo "==============================================="
echo "Log file: $LOG_FILE"
echo ""

# Function to log with timestamp
log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_FILE"
}

# Show current status
log "Checking current status..."
"$PYTHON_BIN" "$SCRIPT_DIR/incremental_update.py" --status-only 2>&1 | tee -a "$LOG_FILE"
echo ""

# Step 1: Metadata vectorization (papers → ClSciAI_Metadata)
if [ "$SKIP_METADATA" = false ]; then
    log "Step 1: Vectorizing paper metadata → ClSciAI_Metadata..."
    if "$PYTHON_BIN" "$SCRIPT_DIR/metadata_vectorization.py" --limit "$METADATA_LIMIT" --batch-size 100 2>&1 | tee -a "$LOG_FILE"; then
        log "✓ Metadata vectorization completed"
    else
        log "✗ Metadata vectorization failed with exit code $?"
        exit 1
    fi
else
    log "Step 1: Skipping metadata vectorization (--skip-metadata)"
fi

echo ""

# Step 2: Author normalization
if [ "$SKIP_AUTHORS" = false ]; then
    log "Step 2: Normalizing authors..."
    # Use --skip-counts to avoid slow publication count update during pipeline
    if "$PYTHON_BIN" "$SCRIPT_DIR/normalize_authors.py" --batch-size 1000 --max-batches "$AUTHOR_BATCHES" --skip-counts 2>&1 | tee -a "$LOG_FILE"; then
        log "✓ Author normalization completed"
    else
        log "✗ Author normalization failed with exit code $?"
        exit 1
    fi
else
    log "Step 2: Skipping author normalization (--skip-authors)"
fi

echo ""

# Step 3: MeSH term normalization
if [ "$SKIP_MESH" = false ]; then
    log "Step 3: Normalizing MeSH terms..."
    if "$PYTHON_BIN" "$SCRIPT_DIR/normalize_mesh_terms.py" 2>&1 | tee -a "$LOG_FILE"; then
        log "✓ MeSH term normalization completed"
    else
        log "⚠ MeSH term normalization failed (non-critical)"
        # Don't exit - MeSH normalization is not critical
    fi
else
    log "Step 3: Skipping MeSH normalization (--skip-mesh)"
fi

echo ""
log "==============================================="
log "Metadata Management Pipeline Complete"
log "==============================================="

# Display summary
log ""
log "Summary Statistics:"
"$PYTHON_BIN" -c '
import os
import sys

from store import db as dbh
from store import weav as weav_store

METADATA_COLLECTION = os.getenv("WEAVIATE_CLASS_SCIAI_METADATA", "ClSciAI_Metadata")
FULLTEXT_COLLECTION = os.getenv("WEAVIATE_CLASS_SCIAI_FULLTEXT", "ClSciAI_Fulltext")

with dbh.connect() as conn:
    with conn.cursor() as cur:
        # Papers with abstracts
        cur.execute("SELECT COUNT(*) FROM pubmed.papers WHERE abstract IS NOT NULL AND length(abstract) > 50")
        papers_with_abstracts = cur.fetchone()[0]
        
        # Normalized authors
        cur.execute("SELECT COUNT(*) FROM pubmed.authors_normalized")
        norm_authors = cur.fetchone()[0]
        
        # MeSH terms
        cur.execute("SELECT COUNT(*) FROM pubmed.mesh_terms")
        mesh_terms = cur.fetchone()[0]
        
        # Fulltext chunks
        cur.execute("SELECT COUNT(*) FROM ops.chunks")
        total_chunks = cur.fetchone()[0]
        
        # Unsynced chunks
        cur.execute("SELECT COUNT(*) FROM ops.chunks WHERE weav_synced = FALSE")
        unsynced_chunks = cur.fetchone()[0]

# Weaviate stats
client = weav_store.connect()

metadata_count = 0
if client.collections.exists(METADATA_COLLECTION):
    col = client.collections.get(METADATA_COLLECTION)
    agg = col.aggregate.over_all(total_count=True)
    metadata_count = agg.total_count

fulltext_count = 0
if client.collections.exists(FULLTEXT_COLLECTION):
    col = client.collections.get(FULLTEXT_COLLECTION)
    agg = col.aggregate.over_all(total_count=True)
    fulltext_count = agg.total_count

client.close()

print(f"")
print(f"  Database:")
print(f"    Papers with abstracts:  {papers_with_abstracts:,}")
print(f"    Normalized authors:     {norm_authors:,}")
print(f"    MeSH terms:             {mesh_terms:,}")
print(f"    Fulltext chunks:        {total_chunks:,}")
print(f"    Chunks unsynced:        {unsynced_chunks:,}")
print(f"")
print(f"  Weaviate Collections:")
print(f"    {METADATA_COLLECTION}: {metadata_count:,} papers")
print(f"    {FULLTEXT_COLLECTION}: {fulltext_count:,} chunks")
print(f"")
' 2>&1 | tee -a "$LOG_FILE"

log ""
log "Next steps:"
log "  - For fulltext upload: python runner.py --stage upload"
log "  - Check status: python metadata/incremental_update.py --status-only"
log "  - Run incremental: python metadata/incremental_update.py --auto"