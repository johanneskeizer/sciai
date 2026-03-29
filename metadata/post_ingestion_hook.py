#!/usr/bin/env python3
"""
post_ingestion_hook.py - Automatic metadata update after ingestion

This script should be called after the PubMed ingestion pipeline completes.
It triggers incremental metadata updates for any new data.

ARCHITECTURE:
- Called from runner.py after successful ingestion
- Triggers metadata vectorization (→ ClSciAI_Metadata)
- Triggers author normalization
- Triggers MeSH normalization
- Does NOT trigger fulltext upload (that's part of runner.py)

Integration:
    # In runner.py, after upload stage:
    if stage == "upload" and success:
        subprocess.run([sys.executable, "metadata/post_ingestion_hook.py", "--skip-if-recent"])

Usage:
    python post_ingestion_hook.py
    python post_ingestion_hook.py --skip-if-recent
    python post_ingestion_hook.py --max-papers 200
"""
import os
import sys
from pathlib import Path
import logging
import subprocess
from datetime import datetime, timedelta


from store import db as dbh

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("PostIngestionHook")

MARKER_DIR = Path("/tmp/sciai_mdmng")


def get_recent_ingestion_stats(hours_back: int = 24) -> dict:
    """Get counts of recently added data."""
    stats = {'papers': 0, 'authors': 0, 'mesh': 0}
    
    try:
        with dbh.connect() as conn:
            with conn.cursor() as cur:
                # Papers added recently
                cur.execute("""
                    SELECT COUNT(*) FROM pubmed.papers
                    WHERE created_at > NOW() - INTERVAL '%s hours'
                """, (hours_back,))
                stats['papers'] = cur.fetchone()[0]
                
                # Authors added recently
                cur.execute("""
                    SELECT COUNT(*) FROM pubmed.authors
                    WHERE created_at > NOW() - INTERVAL '%s hours'
                """, (hours_back,))
                stats['authors'] = cur.fetchone()[0]
                
                # MeSH associations added recently
                cur.execute("""
                    SELECT COUNT(*) FROM pubmed.mesh
                    WHERE created_at > NOW() - INTERVAL '%s hours'
                """, (hours_back,))
                stats['mesh'] = cur.fetchone()[0]
                
    except Exception as e:
        logger.warning(f"Could not get ingestion stats: {e}")
    
    return stats


def should_skip(hours_threshold: float = 1.0) -> bool:
    """Check if hook was run recently."""
    marker_file = MARKER_DIR / "hook_last_run.txt"
    
    if not marker_file.exists():
        return False
    
    try:
        last_run = datetime.fromisoformat(marker_file.read_text().strip())
        elapsed = datetime.now() - last_run
        
        if elapsed < timedelta(hours=hours_threshold):
            minutes_ago = elapsed.total_seconds() / 60
            logger.info(f"Skipping hook (ran {minutes_ago:.0f} min ago, threshold: {hours_threshold}h)")
            return True
        
        return False
        
    except Exception:
        return False


def create_hook_marker():
    """Record that hook was run."""
    MARKER_DIR.mkdir(exist_ok=True)
    marker_file = MARKER_DIR / "hook_last_run.txt"
    marker_file.write_text(datetime.now().isoformat())


def trigger_incremental_update(max_papers: int = 200, max_authors: int = 2000):
    """
    Trigger incremental metadata update.
    """
    # Check for recent ingestion
    stats = get_recent_ingestion_stats(hours_back=24)
    
    logger.info(f"Recent ingestion (24h): {stats['papers']} papers, "
                f"{stats['authors']} authors, {stats['mesh']} MeSH")
    
    if stats['papers'] == 0 and stats['authors'] == 0:
        logger.info("No recent data, skipping update")
        return
    
    # Run incremental update
    script_path = Path(__file__).parent / "incremental_update.py"
    
    if not script_path.exists():
        logger.error(f"incremental_update.py not found at {script_path}")
        return
    
    
    
    logger.info("Triggering incremental metadata update...")
    
    result = subprocess.run(
        [sys.executable, str(script_path),
         "--max-papers", str(max_papers),
         "--max-authors", str(max_authors)],
        env=env,
        capture_output=True,
        text=True,
        cwd=script_path.parent
    )
    
    if result.returncode == 0:
        logger.info("✓ Incremental update completed")
        # Print output for logging
        for line in result.stdout.split('\n'):
            if line.strip():
                logger.info(f"  {line}")
    else:
        logger.error(f"✗ Incremental update failed")
        logger.error(result.stderr)


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Post-ingestion metadata update hook"
    )
    parser.add_argument("--max-papers", type=int, default=200,
                        help="Max papers to vectorize (default: 200)")
    parser.add_argument("--max-authors", type=int, default=2000,
                        help="Max authors to normalize (default: 2000)")
    parser.add_argument("--skip-if-recent", action="store_true",
                        help="Skip if run within last hour")
    parser.add_argument("--force", action="store_true",
                        help="Force run even if recently executed")
    
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info("POST-INGESTION HOOK")
    logger.info("=" * 60)
    
    # Check if should skip
    if args.skip_if_recent and not args.force:
        if should_skip(hours_threshold=1.0):
            return 0
    
    # Run update
    trigger_incremental_update(
        max_papers=args.max_papers,
        max_authors=args.max_authors
    )
    
    # Record that hook ran
    create_hook_marker()
    
    logger.info("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())