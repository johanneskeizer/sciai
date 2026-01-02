#!/usr/bin/env python3
"""
cleanup_garbage_unified.py - Unified garbage cleanup for PostgreSQL AND Weaviate

Removes garbage chunks from the entire pipeline:
  1. ops.chunks (PostgreSQL)
  2. ops.chunk_embeddings (PostgreSQL)
  3. Weaviate vector collections

GARBAGE TYPES DETECTED:
  1. unicode_replacement - Contains � (U+FFFD) from failed PDF extraction
  2. too_short - Less than 50 characters
  3. high_special_char - Over 50% non-alphanumeric (binary/formatting)
  4. section_headers - Just "Introduction", "Methods", etc.
  5. whitespace_only - Empty or whitespace
  6. numeric_only - Table fragments with only numbers

The unicode_replacement type is the PRIMARY garbage source (~52K chunks, 20% of corpus)
caused by scanned PDFs without OCR or encoding issues during extraction.

Usage:
    python cleanup_garbage_unified.py --analyze           # Detailed analysis
    python cleanup_garbage_unified.py --dry-run           # Preview deletions
    python cleanup_garbage_unified.py --execute           # Delete from PostgreSQL only
    python cleanup_garbage_unified.py --execute --weaviate # Delete from both PG and Weaviate

Example workflow:
    1. python cleanup_garbage_unified.py --analyze        # Understand the problem
    2. python cleanup_garbage_unified.py --dry-run        # Check what will be deleted
    3. python cleanup_garbage_unified.py --execute        # Clean PostgreSQL
    4. python cleanup_weaviate_orphans.py --execute       # Sync Weaviate (alternative)
    
    OR in one step:
    3. python cleanup_garbage_unified.py --execute --weaviate  # Clean both
"""

import sys
from pathlib import Path
import argparse
import logging
import os
from typing import List, Tuple, Dict, Set

# Add appstack to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "packages/appstack/src"))

from appstack.store import db as dbh
from appstack.store import weav as weav_store

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ============================================================================
# GARBAGE DETECTION QUERIES
# ============================================================================

GARBAGE_QUERIES = {
    # PRIMARY GARBAGE SOURCE: Unicode replacement characters from failed PDF extraction
    'unicode_replacement': """
        SELECT chunk_id, paper_id, text, 'unicode_replacement' as reason
        FROM ops.chunks
        WHERE text LIKE '%�%'
    """,
    
    'too_short': """
        SELECT chunk_id, paper_id, text, 'too_short' as reason
        FROM ops.chunks
        WHERE LENGTH(TRIM(text)) < 50
        AND text NOT LIKE '%�%'
    """,
    
    'high_special_char': """
        SELECT chunk_id, paper_id, text, 'high_special_char' as reason
        FROM ops.chunks
        WHERE LENGTH(TRIM(text)) >= 50
        AND text NOT LIKE '%�%'
        AND (LENGTH(REGEXP_REPLACE(text, '[^a-zA-Z0-9 ]', '', 'g'))::float / NULLIF(LENGTH(text), 0)) < 0.5
    """,
    
    'whitespace_only': """
        SELECT chunk_id, paper_id, text, 'whitespace_only' as reason
        FROM ops.chunks
        WHERE LENGTH(TRIM(text)) = 0
    """,
    
    'section_headers': """
        SELECT chunk_id, paper_id, text, 'section_header' as reason
        FROM ops.chunks
        WHERE LENGTH(TRIM(text)) < 100
        AND text NOT LIKE '%�%'
        AND LOWER(TRIM(text)) IN (
            'abstract', 'introduction', 'background', 'methods', 'methodology',
            'materials and methods', 'results', 'discussion', 'conclusions',
            'conclusion', 'references', 'acknowledgements', 'acknowledgments',
            'funding', 'conflict of interest', 'conflicts of interest',
            'author contributions', 'data availability', 'supplementary',
            'supplementary material', 'supplementary materials',
            'introduction:', 'methods:', 'results:', 'discussion:', 'conclusions:',
            'abstract:', 'background:', 'objective:', 'objectives:',
            'aim:', 'aims:', 'purpose:', 'summary:', 'keywords:', 'key words:'
        )
    """,
    
    'numeric_only': """
        SELECT chunk_id, paper_id, text, 'numeric_only' as reason
        FROM ops.chunks
        WHERE LENGTH(TRIM(text)) > 0
        AND LENGTH(TRIM(text)) < 200
        AND text NOT LIKE '%�%'
        AND LENGTH(REGEXP_REPLACE(text, '[0-9\\s\\.\\,\\-\\+\\(\\)]', '', 'g')) < 10
    """,
}


# ============================================================================
# ANALYSIS FUNCTIONS
# ============================================================================

def analyze_garbage(conn) -> Dict[str, List[Tuple]]:
    """Analyze all garbage types and return detailed breakdown."""
    results = {}
    
    with conn.cursor() as cur:
        for garbage_type, query in GARBAGE_QUERIES.items():
            logger.info(f"Analyzing: {garbage_type}...")
            cur.execute(query)
            rows = cur.fetchall()
            results[garbage_type] = rows
            logger.info(f"  Found: {len(rows):,} chunks")
    
    return results


def get_all_garbage_chunk_ids(conn) -> List[int]:
    """Get deduplicated list of all garbage chunk IDs."""
    all_ids = set()
    
    with conn.cursor() as cur:
        for garbage_type, query in GARBAGE_QUERIES.items():
            cur.execute(f"SELECT chunk_id FROM ({query}) sub")
            ids = [row[0] for row in cur.fetchall()]
            all_ids.update(ids)
    
    return list(all_ids)


def analyze_affected_papers(conn, chunk_ids: List[int]) -> Dict[str, int]:
    """Analyze how papers are affected by garbage."""
    if not chunk_ids:
        return {}
    
    with conn.cursor() as cur:
        # Papers by garbage severity
        cur.execute("""
            WITH garbage_stats AS (
                SELECT 
                    c.paper_id,
                    COUNT(*) as total_chunks,
                    SUM(CASE WHEN c.chunk_id = ANY(%s) THEN 1 ELSE 0 END) as garbage_chunks
                FROM ops.chunks c
                GROUP BY c.paper_id
            )
            SELECT 
                CASE 
                    WHEN garbage_chunks = total_chunks THEN 'fully_garbage'
                    WHEN garbage_chunks::float / total_chunks >= 0.5 THEN 'mostly_garbage'
                    WHEN garbage_chunks > 0 THEN 'some_garbage'
                    ELSE 'clean'
                END as category,
                COUNT(*) as paper_count,
                SUM(garbage_chunks) as garbage_chunk_count
            FROM garbage_stats
            GROUP BY 1
            ORDER BY 1
        """, (chunk_ids,))
        
        results = {}
        for cat, count, garbage_count in cur.fetchall():
            results[cat] = {'papers': count, 'chunks': garbage_count or 0}
        
        return results


def show_samples(garbage_results: Dict, samples_per_type: int = 5):
    """Show sample garbage chunks for review."""
    logger.info("\n" + "=" * 70)
    logger.info("SAMPLE GARBAGE CHUNKS")
    logger.info("=" * 70)
    
    for garbage_type, rows in garbage_results.items():
        if not rows:
            continue
        
        logger.info(f"\n--- {garbage_type.upper()} ({len(rows):,} total) ---")
        
        for chunk_id, paper_id, text, reason in rows[:samples_per_type]:
            text_preview = repr(text[:80]) if text else 'NULL'
            logger.info(f"  chunk_id={chunk_id}, paper={paper_id}")
            logger.info(f"    {text_preview}")


def print_summary(garbage_results: Dict, all_ids: List[int], total_chunks: int, 
                  paper_impact: Dict = None):
    """Print comprehensive summary of garbage analysis."""
    logger.info("\n" + "=" * 70)
    logger.info("GARBAGE ANALYSIS SUMMARY")
    logger.info("=" * 70)
    
    logger.info("\nBy garbage type:")
    for garbage_type, rows in garbage_results.items():
        count = len(rows)
        pct = 100.0 * count / total_chunks if total_chunks else 0
        marker = " ◀ PRIMARY" if garbage_type == 'unicode_replacement' and count > 1000 else ""
        logger.info(f"  {garbage_type:<25} {count:>10,} ({pct:>5.1f}%){marker}")
    
    logger.info(f"  {'-'*50}")
    unique_pct = 100.0 * len(all_ids) / total_chunks if total_chunks else 0
    logger.info(f"  {'Unique garbage chunks':<25} {len(all_ids):>10,} ({unique_pct:>5.1f}%)")
    
    if paper_impact:
        logger.info("\nPaper-level impact:")
        for cat in ['fully_garbage', 'mostly_garbage', 'some_garbage', 'clean']:
            if cat in paper_impact:
                info = paper_impact[cat]
                logger.info(f"  {cat:<20} {info['papers']:>8,} papers ({info['chunks']:,} garbage chunks)")
    
    logger.info(f"\n  After cleanup: {total_chunks - len(all_ids):,} clean chunks remain")


# ============================================================================
# DELETION FUNCTIONS
# ============================================================================

def check_embeddings_exist(conn, chunk_ids: List[int]) -> Tuple[int, int]:
    """Check how many garbage chunks have embeddings."""
    if not chunk_ids:
        return (0, 0)
    
    with conn.cursor() as cur:
        batch_size = 10000
        with_embeddings = 0
        
        for i in range(0, len(chunk_ids), batch_size):
            batch = chunk_ids[i:i + batch_size]
            placeholders = ','.join(['%s'] * len(batch))
            cur.execute(f"""
                SELECT COUNT(*) FROM ops.chunk_embeddings
                WHERE chunk_id IN ({placeholders})
            """, batch)
            with_embeddings += cur.fetchone()[0]
    
    return (with_embeddings, len(chunk_ids) - with_embeddings)


def delete_from_postgres(conn, chunk_ids: List[int], dry_run: bool = True) -> Dict[str, int]:
    """Delete garbage chunks and embeddings from PostgreSQL."""
    if not chunk_ids:
        return {'embeddings': 0, 'chunks': 0}
    
    stats = {'embeddings': 0, 'chunks': 0}
    batch_size = 5000
    
    if dry_run:
        with_emb, without_emb = check_embeddings_exist(conn, chunk_ids)
        logger.info(f"\n[DRY RUN] Would delete from PostgreSQL:")
        logger.info(f"  Chunks:     {len(chunk_ids):,}")
        logger.info(f"  Embeddings: {with_emb:,}")
        logger.info(f"  (Chunks not yet embedded: {without_emb:,})")
        return {'embeddings': with_emb, 'chunks': len(chunk_ids)}
    
    logger.info(f"\nDeleting {len(chunk_ids):,} garbage chunks from PostgreSQL...")
    
    with conn.cursor() as cur:
        for i in range(0, len(chunk_ids), batch_size):
            batch = chunk_ids[i:i + batch_size]
            placeholders = ','.join(['%s'] * len(batch))
            
            # Delete embeddings first (foreign key)
            cur.execute(f"""
                DELETE FROM ops.chunk_embeddings
                WHERE chunk_id IN ({placeholders})
            """, batch)
            stats['embeddings'] += cur.rowcount
            
            # Delete chunks
            cur.execute(f"""
                DELETE FROM ops.chunks
                WHERE chunk_id IN ({placeholders})
            """, batch)
            stats['chunks'] += cur.rowcount
            
            conn.commit()
            
            progress = i + len(batch)
            if progress % 20000 == 0 or progress == len(chunk_ids):
                logger.info(f"  PostgreSQL progress: {progress:,}/{len(chunk_ids):,}")
    
    logger.info(f"  ✓ Deleted {stats['chunks']:,} chunks, {stats['embeddings']:,} embeddings")
    return stats


def delete_from_weaviate(client, collection_name: str, chunk_ids: Set[int], 
                         dry_run: bool = True) -> int:
    """Delete garbage vectors from Weaviate by chunk_id."""
    logger.info(f"\nScanning Weaviate collection '{collection_name}' for garbage vectors...")
    
    collection = client.collections.get(collection_name)
    
    # Find objects with garbage chunk_ids
    garbage_objects = []
    scanned = 0
    
    try:
        for obj in collection.iterator(include_vector=False):
            scanned += 1
            props = obj.properties
            chunk_id = props.get('chunk_id')
            
            if chunk_id is not None and int(chunk_id) in chunk_ids:
                garbage_objects.append({
                    'uuid': str(obj.uuid),
                    'paper_id': props.get('paper_id'),
                    'chunk_id': chunk_id,
                })
            
            if scanned % 50000 == 0:
                logger.info(f"  Scanned {scanned:,} vectors, found {len(garbage_objects):,} garbage...")
    
    except Exception as e:
        logger.error(f"Error scanning Weaviate: {e}")
        raise
    
    logger.info(f"  Scanned {scanned:,} total vectors")
    logger.info(f"  Found {len(garbage_objects):,} garbage vectors to delete")
    
    if not garbage_objects:
        return 0
    
    if dry_run:
        logger.info(f"\n[DRY RUN] Would delete {len(garbage_objects):,} vectors from Weaviate")
        return len(garbage_objects)
    
    # Actual deletion
    logger.info(f"\nDeleting {len(garbage_objects):,} vectors from Weaviate...")
    
    deleted = 0
    for i, obj in enumerate(garbage_objects):
        try:
            collection.data.delete_by_id(obj['uuid'])
            deleted += 1
        except Exception as e:
            logger.warning(f"  Failed to delete {obj['uuid']}: {e}")
        
        if (i + 1) % 5000 == 0:
            logger.info(f"  Weaviate progress: {deleted:,}/{len(garbage_objects):,}")
    
    logger.info(f"  ✓ Deleted {deleted:,} vectors from Weaviate")
    return deleted


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Unified garbage cleanup for PostgreSQL and Weaviate",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --analyze                    # Detailed analysis only
  %(prog)s --dry-run                    # Preview what would be deleted
  %(prog)s --execute                    # Delete from PostgreSQL only
  %(prog)s --execute --weaviate         # Delete from PostgreSQL AND Weaviate
        """
    )
    
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--analyze', action='store_true',
                      help='Analyze garbage without deletion')
    mode.add_argument('--dry-run', action='store_true',
                      help='Show what would be deleted')
    mode.add_argument('--execute', action='store_true',
                      help='Actually delete garbage')
    
    parser.add_argument('--weaviate', action='store_true',
                        help='Also clean Weaviate (with --execute or --dry-run)')
    parser.add_argument('--collection', type=str,
                        default=os.getenv('WEAVIATE_CLASS_SCIAI', 'ClSciAI_Fulltext'),
                        help='Weaviate collection name (default: ClSciAI_Fulltext)')
    parser.add_argument('--samples', type=int, default=5,
                        help='Number of samples to show per garbage type')
    parser.add_argument('--skip-confirm', action='store_true',
                        help='Skip confirmation prompt (for scripting)')
    
    args = parser.parse_args()
    
    logger.info("=" * 70)
    logger.info("SCIAI UNIFIED GARBAGE CLEANUP")
    logger.info("=" * 70)
    
    pg_conn = None
    weav_client = None
    
    try:
        # Connect to PostgreSQL
        logger.info("\nConnecting to PostgreSQL...")
        pg_conn = dbh.connect()
        
        # Get current totals
        with pg_conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM ops.chunks")
            total_chunks = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM ops.chunk_embeddings")
            total_embeddings = cur.fetchone()[0]
        
        logger.info(f"\nCurrent state:")
        logger.info(f"  Total chunks:     {total_chunks:,}")
        logger.info(f"  Total embeddings: {total_embeddings:,}")
        
        # Analyze garbage
        logger.info("\nAnalyzing garbage chunks...")
        garbage_results = analyze_garbage(pg_conn)
        all_ids = get_all_garbage_chunk_ids(pg_conn)
        chunk_id_set = set(all_ids)
        
        # Paper-level impact
        logger.info("\nAnalyzing paper-level impact...")
        paper_impact = analyze_affected_papers(pg_conn, all_ids)
        
        # Print summary
        print_summary(garbage_results, all_ids, total_chunks, paper_impact)
        
        # Show samples
        if args.samples > 0:
            show_samples(garbage_results, args.samples)
        
        if args.analyze:
            logger.info("\n[ANALYZE MODE] No deletions performed.")
            return 0
        
        # Connect to Weaviate if needed
        if args.weaviate:
            logger.info(f"\nConnecting to Weaviate (collection: {args.collection})...")
            weav_client = weav_store.connect()
        
        # Dry run
        if args.dry_run:
            logger.info("\n" + "=" * 70)
            logger.info("DRY RUN PREVIEW")
            logger.info("=" * 70)
            
            delete_from_postgres(pg_conn, all_ids, dry_run=True)
            
            if args.weaviate and weav_client:
                delete_from_weaviate(weav_client, args.collection, chunk_id_set, dry_run=True)
            
            logger.info("\n[DRY RUN] Use --execute to actually delete.")
            return 0
        
        # Execute
        if args.execute:
            logger.info("\n" + "=" * 70)
            logger.info("⚠️  DELETION CONFIRMATION")
            logger.info("=" * 70)
            logger.info(f"  Chunks to delete:     {len(all_ids):,}")
            logger.info(f"  Delete from Weaviate: {'Yes' if args.weaviate else 'No'}")
            
            if not args.skip_confirm:
                response = input("\nType 'DELETE' to confirm: ")
                if response != 'DELETE':
                    logger.info("Aborted.")
                    return 0
            
            # Delete from PostgreSQL
            pg_stats = delete_from_postgres(pg_conn, all_ids, dry_run=False)
            
            # Delete from Weaviate
            weav_deleted = 0
            if args.weaviate and weav_client:
                weav_deleted = delete_from_weaviate(weav_client, args.collection, 
                                                    chunk_id_set, dry_run=False)
            
            # Final summary
            logger.info("\n" + "=" * 70)
            logger.info("✓ CLEANUP COMPLETE")
            logger.info("=" * 70)
            
            with pg_conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM ops.chunks")
                new_chunks = cur.fetchone()[0]
                cur.execute("SELECT COUNT(*) FROM ops.chunk_embeddings")
                new_embeddings = cur.fetchone()[0]
            
            logger.info(f"\nPostgreSQL:")
            logger.info(f"  Chunks:     {new_chunks:,} (was {total_chunks:,}, deleted {pg_stats['chunks']:,})")
            logger.info(f"  Embeddings: {new_embeddings:,} (was {total_embeddings:,}, deleted {pg_stats['embeddings']:,})")
            
            if args.weaviate:
                logger.info(f"\nWeaviate:")
                logger.info(f"  Vectors deleted: {weav_deleted:,}")
            
            # Suggest next step if Weaviate wasn't cleaned
            if not args.weaviate and weav_deleted == 0:
                logger.info("\n💡 TIP: Run with --weaviate to also clean Weaviate vectors")
                logger.info("   Or run: python cleanup_weaviate_orphans.py --execute")
            
            return 0
        
    except Exception as e:
        logger.error(f"Cleanup failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    finally:
        if pg_conn:
            pg_conn.close()
        if weav_client:
            weav_client.close()


if __name__ == "__main__":
    sys.exit(main())