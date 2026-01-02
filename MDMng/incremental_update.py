#!/usr/bin/env python3
"""
incremental_update.py - Incremental metadata management updates

Triggered automatically when new batches are added to the database.
Updates only new/changed data instead of reprocessing everything.

ARCHITECTURE:
- Metadata vectorization → ClSciAI_Metadata (ONE vector per paper)
- Fulltext pipeline → ClSciAI_Fulltext (multiple chunks per paper, via runner.py)
- Author normalization → pubmed.authors_normalized
- MeSH normalization → pubmed.mesh_terms

Usage:
    python incremental_update.py --status-only       # Check what needs updating
    python incremental_update.py --auto              # Auto mode with threshold
    python incremental_update.py --force             # Force update everything
    python incremental_update.py --max-papers 500    # Limit papers to process
"""
import os
import sys
from pathlib import Path
from typing import Dict, Any
import logging
from datetime import datetime, timedelta
import subprocess


from store import db as dbh
from store import weav as weav_store
from _infra.config import load_settings

settings = load_settings()

METADATA_COLLECTION = os.getenv("WEAVIATE_CLASS_SCIAI_METADATA", "ClSciAI_Metadata")
FULLTEXT_COLLECTION = os.getenv("WEAVIATE_CLASS_SCIAI_FULLTEXT", "ClSciAI_Fulltext")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("IncrementalUpdate")

MARKER_DIR = Path("/tmp/sciai_mdmng")


def get_update_status() -> Dict[str, Any]:
    """
    Check what needs updating across all pipelines.
    
    Returns comprehensive status dictionary.
    """
    status = {
        'metadata_pending': 0,
        'authors_pending': 0,
        'mesh_pending': 0,
        'fulltext_chunks_unsynced': 0,
        'needs_update': False,
    }
    
    try:
        conn = dbh.connect()
        client = weav_store.connect()
        
        with conn.cursor() as cur:
            # Count papers with abstracts
            cur.execute("""
                SELECT COUNT(*) FROM pubmed.papers 
                WHERE abstract IS NOT NULL AND LENGTH(abstract) > 50
            """)
            total_with_abstract = cur.fetchone()[0]
        
        # Papers in metadata collection
        if client.collections.exists(METADATA_COLLECTION):
            collection = client.collections.get(METADATA_COLLECTION)
            agg = collection.aggregate.over_all(total_count=True)
            papers_in_metadata = agg.total_count
        else:
            papers_in_metadata = 0
        
        status['metadata_pending'] = total_with_abstract - papers_in_metadata
        status['metadata_total'] = total_with_abstract
        status['metadata_done'] = papers_in_metadata
        
        with conn.cursor() as cur:
            # Authors needing normalization
            cur.execute("""
                SELECT COUNT(*)
                FROM pubmed.authors a
                WHERE NOT EXISTS (
                    SELECT 1 FROM pubmed.author_mapping am
                    WHERE am.author_id = a.author_id
                )
            """)
            status['authors_pending'] = cur.fetchone()[0]
            
            # MeSH terms needing normalization
            cur.execute("""
                SELECT 
                    (SELECT COUNT(DISTINCT descriptor) FROM pubmed.mesh) -
                    (SELECT COUNT(*) FROM pubmed.mesh_terms)
            """)
            result = cur.fetchone()[0]
            status['mesh_pending'] = max(0, result) if result else 0
            
            # Fulltext chunks not synced to Weaviate
            cur.execute("""
                SELECT COUNT(*) FROM ops.chunks
                WHERE weav_synced = FALSE
            """)
            status['fulltext_chunks_unsynced'] = cur.fetchone()[0]
        
        status['needs_update'] = (
            status['metadata_pending'] > 0 or
            status['authors_pending'] > 0 or
            status['mesh_pending'] > 0 or
            status['fulltext_chunks_unsynced'] > 0
        )
        
        conn.close()
        client.close()
        
    except Exception as e:
        logger.error(f"Failed to get status: {e}")
    
    return status


def run_metadata_vectorization(limit: int = 500) -> int:
    """
    Run metadata vectorization for new papers.
    
    Returns number of papers processed.
    """
    logger.info(f"Running metadata vectorization (limit={limit})...")
    
    script_path = Path(__file__).parent / "metadata_vectorization.py"
    
    if not script_path.exists():
        logger.error(f"Script not found: {script_path}")
        return 0
    
    env = os.environ.copy()
    result = subprocess.run(
        [sys.executable, str(script_path), "--limit", str(limit)],
        env=env,
        capture_output=True,
        text=True,
        cwd=script_path.parent
    )
    
    if result.returncode == 0:
        # Parse output for count
        for line in result.stdout.split('\n'):
            if 'METADATA_VECTORIZATION_SUCCESS' in line:
                parts = line.split()
                for part in parts:
                    if part.startswith('uploaded='):
                        return int(part.split('=')[1])
        logger.info("Metadata vectorization completed")
        return limit  # Estimate
    else:
        logger.error(f"Metadata vectorization failed: {result.stderr}")
        return 0


def run_author_normalization(limit: int = 2000) -> int:
    """
    Run author normalization for new authors.
    
    Returns number of authors processed.
    """
    logger.info(f"Running author normalization (limit={limit})...")
    
    script_path = Path(__file__).parent / "normalize_authors.py"
    
    if not script_path.exists():
        logger.error(f"Script not found: {script_path}")
        return 0
    
        
    # Calculate batches
    batch_size = 1000
    max_batches = (limit + batch_size - 1) // batch_size
    
    result = subprocess.run(
        [sys.executable, str(script_path), 
         "--batch-size", str(batch_size),
         "--max-batches", str(max_batches)],
        env=env,
        capture_output=True,
        text=True,
        cwd=script_path.parent
    )
    
    if result.returncode == 0:
        # Parse output
        for line in result.stdout.split('\n'):
            if 'AUTHOR_NORMALIZATION_SUCCESS' in line:
                parts = line.split()
                for part in parts:
                    if part.startswith('authors='):
                        return int(part.split('=')[1])
        logger.info("Author normalization completed")
        return limit
    else:
        logger.error(f"Author normalization failed: {result.stderr}")
        return 0


def run_mesh_normalization() -> int:
    """
    Run MeSH term normalization.
    
    Returns number of terms processed.
    """
    logger.info("Running MeSH normalization...")
    
    script_path = Path(__file__).parent / "normalize_mesh_terms.py"
    
    if not script_path.exists():
        logger.error(f"Script not found: {script_path}")
        return 0
    
        
    result = subprocess.run(
        [sys.executable, str(script_path)],
        env=env,
        capture_output=True,
        text=True,
        cwd=script_path.parent
    )
    
    if result.returncode == 0:
        logger.info("MeSH normalization completed")
        return 1  # Success indicator
    else:
        logger.warning(f"MeSH normalization issue: {result.stderr}")
        return 0


def check_and_update(
    max_papers: int = 500,
    max_authors: int = 2000,
    force: bool = False
) -> Dict[str, int]:
    """
    Check for new data and update incrementally.
    
    Args:
        max_papers: Max papers to process for metadata vectorization
        max_authors: Max authors to process for normalization
        force: Run even if nothing detected as pending
    
    Returns:
        Dict with counts of what was updated
    """
    logger.info("Checking for updates...")
    
    status = get_update_status()
    
    logger.info(f"Status: {status['metadata_pending']:,} metadata, "
                f"{status['authors_pending']:,} authors, "
                f"{status['mesh_pending']:,} MeSH, "
                f"{status['fulltext_chunks_unsynced']:,} fulltext chunks pending")
    
    if not status['needs_update'] and not force:
        logger.info("No updates needed")
        return {'metadata': 0, 'authors': 0, 'mesh': 0}
    
    results = {'metadata': 0, 'authors': 0, 'mesh': 0}
    
    # Process metadata vectorization
    if status['metadata_pending'] > 0 or force:
        results['metadata'] = run_metadata_vectorization(limit=max_papers)
    
    # Process authors
    if status['authors_pending'] > 0 or force:
        results['authors'] = run_author_normalization(limit=max_authors)
    
    # Process MeSH terms
    if status['mesh_pending'] > 0 or force:
        results['mesh'] = run_mesh_normalization()
    
    # Note: Fulltext upload is handled by runner.py --stage upload
    # We don't trigger it here to keep concerns separated
    if status['fulltext_chunks_unsynced'] > 0:
        logger.info(f"Note: {status['fulltext_chunks_unsynced']:,} fulltext chunks need upload")
        logger.info("  Run: python runner.py --stage upload")
    
    return results


def create_update_marker():
    """Create marker file indicating update was run."""
    MARKER_DIR.mkdir(exist_ok=True)
    marker_file = MARKER_DIR / "auto_update_last_run.txt"
    marker_file.write_text(datetime.now().isoformat())
    logger.debug(f"Update marker created: {marker_file}")


def should_auto_update(hours_threshold: int = 6) -> bool:
    """
    Check if auto-update should run based on last update time.
    
    Default threshold is 6 hours.
    """
    marker_file = MARKER_DIR / "auto_update_last_run.txt"
    
    if not marker_file.exists():
        return True
    
    try:
        last_run = datetime.fromisoformat(marker_file.read_text().strip())
        elapsed = datetime.now() - last_run
        
        should_run = elapsed > timedelta(hours=hours_threshold)
        
        if not should_run:
            hours_ago = elapsed.total_seconds() / 3600
            logger.info(f"Auto-update skipped ({hours_ago:.1f}h since last run, threshold: {hours_threshold}h)")
        
        return should_run
        
    except Exception as e:
        logger.warning(f"Could not read marker file: {e}")
        return True


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Incremental metadata management updates"
    )
    parser.add_argument("--max-papers", type=int, default=500,
                        help="Max papers to vectorize per run (default: 500)")
    parser.add_argument("--max-authors", type=int, default=2000,
                        help="Max authors to normalize per run (default: 2000)")
    parser.add_argument("--force", action="store_true",
                        help="Force update even if nothing pending")
    parser.add_argument("--auto", action="store_true",
                        help="Auto mode (respects time threshold)")
    parser.add_argument("--status-only", action="store_true",
                        help="Only show status, don't update")
    parser.add_argument("--threshold-hours", type=int, default=6,
                        help="Hours threshold for auto mode (default: 6)")
    
    args = parser.parse_args()
    
    # Status only mode
    if args.status_only:
        status = get_update_status()
        print(f"\n{'='*60}")
        print("Incremental Update Status")
        print(f"{'='*60}")
        print(f"  Metadata vectorization:")
        print(f"    Total with abstract:  {status.get('metadata_total', 0):,}")
        print(f"    Already vectorized:   {status.get('metadata_done', 0):,}")
        print(f"    Pending:              {status['metadata_pending']:,}")
        print(f"  Author normalization:")
        print(f"    Pending:              {status['authors_pending']:,}")
        print(f"  MeSH normalization:")
        print(f"    Pending:              {status['mesh_pending']:,}")
        print(f"  Fulltext Weaviate sync:")
        print(f"    Chunks unsynced:      {status['fulltext_chunks_unsynced']:,}")
        print(f"  ---")
        print(f"  Needs update:           {status['needs_update']}")
        print(f"{'='*60}\n")
        return 0
    
    # Auto mode with threshold
    if args.auto and not should_auto_update(args.threshold_hours):
        return 0
    
    # Run updates
    results = check_and_update(
        max_papers=args.max_papers,
        max_authors=args.max_authors,
        force=args.force
    )
    
    logger.info(f"✓ Update complete: {results['metadata']} metadata, "
                f"{results['authors']} authors, {results['mesh']} MeSH")
    
    # Update marker for auto mode
    if args.auto:
        create_update_marker()
    
    print(f"UPDATE_SUCCESS metadata={results['metadata']} authors={results['authors']} mesh={results['mesh']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())