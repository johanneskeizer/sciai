#!/usr/bin/env python3
"""
cleanup_weaviate_orphans.py - Remove vectors from Weaviate that no longer exist in PostgreSQL

After deleting garbage chunks from PostgreSQL, the corresponding vectors
still exist in Weaviate. This script finds and removes them.

Usage:
    python cleanup_weaviate_orphans.py --dry-run      # Preview what will be deleted
    python cleanup_weaviate_orphans.py --execute      # Actually delete
"""

import sys
from pathlib import Path
import argparse
import logging
from typing import List, Set, Tuple

# Add appstack to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "packages/appstack/src"))

from appstack.store import db as dbh
from appstack.store import weav as weav_store
import os

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def get_postgres_chunk_ids(conn) -> Set[Tuple[int, int]]:
    """
    Get all (paper_id, chunk_id) pairs that exist in PostgreSQL.
    """
    logger.info("Fetching chunk IDs from PostgreSQL...")
    
    with conn.cursor() as cur:
        cur.execute("SELECT paper_id, chunk_id FROM ops.chunks")
        rows = cur.fetchall()
    
    chunk_set = {(int(r[0]), int(r[1])) for r in rows}
    logger.info(f"  Found {len(chunk_set):,} chunks in PostgreSQL")
    return chunk_set


def get_weaviate_objects(client, collection_name: str) -> List[dict]:
    """
    Get all objects from Weaviate with their paper_id and chunk_id.
    """
    logger.info(f"Fetching objects from Weaviate collection '{collection_name}'...")
    
    collection = client.collections.get(collection_name)
    
    objects = []
    batch_size = 1000
    offset = 0
    
    # Use iterator to fetch all objects
    try:
        for obj in collection.iterator(include_vector=False):
            props = obj.properties
            objects.append({
                'uuid': str(obj.uuid),
                'paper_id': props.get('paper_id'),
                'chunk_id': props.get('chunk_id'),
            })
            
            if len(objects) % 10000 == 0:
                logger.info(f"  Fetched {len(objects):,} objects...")
    
    except Exception as e:
        logger.error(f"Error fetching from Weaviate: {e}")
        raise
    
    logger.info(f"  Found {len(objects):,} objects in Weaviate")
    return objects


def find_orphans(weaviate_objects: List[dict], postgres_chunks: Set[Tuple[int, int]]) -> List[dict]:
    """
    Find Weaviate objects that don't have corresponding PostgreSQL chunks.
    """
    logger.info("Finding orphan vectors...")
    
    orphans = []
    for obj in weaviate_objects:
        paper_id = obj.get('paper_id')
        chunk_id = obj.get('chunk_id')
        
        if paper_id is None or chunk_id is None:
            # Missing IDs - mark as orphan
            orphans.append(obj)
        elif (int(paper_id), int(chunk_id)) not in postgres_chunks:
            # Not in PostgreSQL anymore - orphan
            orphans.append(obj)
    
    logger.info(f"  Found {len(orphans):,} orphan vectors")
    return orphans


def delete_orphans(client, collection_name: str, orphans: List[dict], dry_run: bool = True) -> int:
    """
    Delete orphan vectors from Weaviate.
    """
    if not orphans:
        logger.info("No orphans to delete.")
        return 0
    
    if dry_run:
        logger.info(f"\n{'='*70}")
        logger.info("DRY RUN - Would delete:")
        logger.info(f"  {len(orphans):,} orphan vectors from Weaviate")
        logger.info(f"{'='*70}")
        
        # Show samples
        logger.info("\nSample orphans:")
        for obj in orphans[:10]:
            logger.info(f"  uuid={obj['uuid'][:8]}... paper_id={obj['paper_id']} chunk_id={obj['chunk_id']}")
        if len(orphans) > 10:
            logger.info(f"  ... and {len(orphans) - 10} more")
        
        return len(orphans)
    
    # Actual deletion
    logger.info(f"\nDeleting {len(orphans):,} orphan vectors from Weaviate...")
    
    collection = client.collections.get(collection_name)
    
    deleted = 0
    batch_size = 100
    
    for i in range(0, len(orphans), batch_size):
        batch = orphans[i:i + batch_size]
        uuids = [obj['uuid'] for obj in batch]
        
        try:
            # Delete batch
            for uuid in uuids:
                try:
                    collection.data.delete_by_id(uuid)
                    deleted += 1
                except Exception as e:
                    logger.warning(f"  Failed to delete {uuid}: {e}")
        except Exception as e:
            logger.error(f"Batch delete error: {e}")
        
        if (i + batch_size) % 1000 == 0:
            logger.info(f"  Progress: {deleted:,}/{len(orphans):,} deleted...")
    
    logger.info(f"\n{'='*70}")
    logger.info(f"✓ Deleted {deleted:,} orphan vectors from Weaviate")
    logger.info(f"{'='*70}")
    
    return deleted


def main():
    parser = argparse.ArgumentParser(
        description="Clean orphan vectors from Weaviate"
    )
    
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true',
                      help='Show what would be deleted')
    mode.add_argument('--execute', action='store_true',
                      help='Actually delete orphan vectors')
    
    parser.add_argument('--collection', type=str,
                        default=os.getenv('WEAVIATE_CLASS_SCIAI', 'ClSciAI_Papers'),
                        help='Weaviate collection name')
    
    args = parser.parse_args()
    
    logger.info("=" * 70)
    logger.info("WEAVIATE ORPHAN VECTOR CLEANUP")
    logger.info("=" * 70)
    logger.info(f"Collection: {args.collection}")
    
    try:
        # Connect to databases
        logger.info("\nConnecting to databases...")
        pg_conn = dbh.connect()
        weav_client = weav_store.connect()
        
        # Get PostgreSQL chunks
        postgres_chunks = get_postgres_chunk_ids(pg_conn)
        
        # Get Weaviate objects
        weaviate_objects = get_weaviate_objects(weav_client, args.collection)
        
        # Find orphans
        orphans = find_orphans(weaviate_objects, postgres_chunks)
        
        if not orphans:
            logger.info("\n✓ No orphan vectors found. Weaviate is in sync with PostgreSQL.")
            return 0
        
        # Calculate stats
        orphan_pct = 100.0 * len(orphans) / len(weaviate_objects) if weaviate_objects else 0
        logger.info(f"\nOrphan analysis:")
        logger.info(f"  Weaviate vectors:   {len(weaviate_objects):,}")
        logger.info(f"  PostgreSQL chunks:  {len(postgres_chunks):,}")
        logger.info(f"  Orphans to delete:  {len(orphans):,} ({orphan_pct:.1f}%)")
        
        if args.dry_run:
            delete_orphans(weav_client, args.collection, orphans, dry_run=True)
            logger.info("\n[DRY RUN] Use --execute to actually delete.")
            return 0
        
        if args.execute:
            # Confirmation
            logger.info(f"\n⚠️  About to delete {len(orphans):,} vectors from Weaviate!")
            response = input("Type 'DELETE' to confirm: ")
            if response != 'DELETE':
                logger.info("Aborted.")
                return 0
            
            deleted = delete_orphans(weav_client, args.collection, orphans, dry_run=False)
            
            # Verify
            logger.info("\nVerifying...")
            new_count = 0
            collection = weav_client.collections.get(args.collection)
            agg = collection.aggregate.over_all(total_count=True)
            new_count = agg.total_count
            
            logger.info(f"  Weaviate vectors now: {new_count:,}")
            logger.info(f"  PostgreSQL chunks:    {len(postgres_chunks):,}")
            
            if new_count == len(postgres_chunks):
                logger.info("\n✓ Weaviate is now in sync with PostgreSQL!")
            
            return 0
        
    except Exception as e:
        logger.error(f"Cleanup failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    finally:
        if 'pg_conn' in locals():
            pg_conn.close()
        if 'weav_client' in locals():
            weav_client.close()


if __name__ == "__main__":
    sys.exit(main())