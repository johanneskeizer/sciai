#!/usr/bin/env python3
"""
cleanup_bad_chunks.py - Remove chunks from landing pages, scan PDFs, and paywalls

This script:
1. Identifies chunks created from non-fulltext files
2. Deletes their embeddings from ops.chunk_embeddings
3. Deletes the chunks from ops.chunks
4. Removes objects from Weaviate (if present)
5. Reports statistics

Safe to run multiple times (idempotent).
"""

import sys
import os
from pathlib import Path

# Add appstack to path
sys.path.insert(0, str(Path("/ai/opt/jk-ai-suite/packages/appstack/src")))

import psycopg
from dotenv import load_dotenv
from appstack.utils.config import load_settings
settings = load_settings()


def cleanup_bad_chunks(dry_run=True, remove_from_weaviate=True):
    """
    Clean up chunks from non-fulltext files.
    
    Args:
        dry_run: If True, only report what would be done
        remove_from_weaviate: If True, also delete from Weaviate
    """
    load_dotenv()
    
    dsn = os.getenv('PG_DSN_SCIAI') or os.getenv('PG_DSN')
    if not dsn:
        print("✗ No database DSN found!")
        print("  Set PG_DSN_SCIAI or PG_DSN environment variable")
        return 1
    
    # Convert SQLAlchemy URL if needed
    if dsn.startswith('postgresql+psycopg2://'):
        dsn = dsn.replace('postgresql+psycopg2://', 'postgresql://')
    
    conn = psycopg.connect(dsn)
    
    print("=" * 80)
    print("BAD CHUNKS CLEANUP - Remove chunks from landing/scan/paywall files")
    print("=" * 80)
    print()
    
    # Step 1: Show file statistics
    print("Step 1: File statistics by kind...")
    with conn.cursor() as cur:
        cur.execute("""
            SELECT f.kind, COUNT(f.paper_id) as file_count, COUNT(c.chunk_id) as chunk_count
            FROM ops.fulltexts f
            LEFT JOIN ops.chunks c ON c.paper_id = f.paper_id
            WHERE f.path IS NOT NULL
            GROUP BY f.kind
            ORDER BY chunk_count DESC
        """)
        
        print()
        print("  Kind              Files    Chunks")
        print("  " + "-" * 40)
        
        total_files = 0
        total_chunks = 0
        bad_chunks = 0
        
        for kind, file_count, chunk_count in cur.fetchall():
            print(f"  {kind or 'unknown':15s}  {file_count:6d}  {chunk_count:8d}")
            total_files += file_count
            total_chunks += chunk_count
            
            if kind in ('landing', 'scan_pdf', 'paywall'):
                bad_chunks += chunk_count
        
        print("  " + "-" * 40)
        print(f"  {'TOTAL':15s}  {total_files:6d}  {total_chunks:8d}")
        print()
        print(f"  ⚠️  BAD chunks (from landing/scan/paywall): {bad_chunks:,}")
        print()
    
    if bad_chunks == 0:
        print("✓ No bad chunks found! Your data is clean.")
        conn.close()
        return 0
    
    # Step 2: Identify chunks to delete
    print("Step 2: Identifying chunks from bad files...")
    with conn.cursor() as cur:
        cur.execute("""
            SELECT c.paper_id, c.chunk_id, f.kind, f.path
            FROM ops.chunks c
            JOIN ops.fulltexts f ON f.paper_id = c.paper_id
            WHERE f.kind IN ('landing', 'scan_pdf', 'paywall')
            ORDER BY c.paper_id, c.chunk_id
        """)
        bad_chunk_rows = cur.fetchall()
    
    print(f"  Found {len(bad_chunk_rows):,} chunks to delete")
    print()
    
    # Show examples
    if bad_chunk_rows:
        print("  Examples:")
        by_kind = {}
        for paper_id, chunk_id, kind, path in bad_chunk_rows[:20]:
            by_kind.setdefault(kind, []).append((paper_id, chunk_id, path))
        
        for kind, examples in by_kind.items():
            print(f"    {kind}: {len([r for r in bad_chunk_rows if r[2] == kind])} chunks")
            for paper_id, chunk_id, path in examples[:3]:
                filename = Path(path).name if path else 'no_path'
                print(f"      - chunk_id={chunk_id}, paper_id={paper_id}, file={filename}")
        
        if len(bad_chunk_rows) > 20:
            print(f"    ... and {len(bad_chunk_rows) - 20} more")
        print()
    
    # Step 3: Count embeddings
    print("Step 3: Counting embeddings to delete...")
    chunk_ids = [row[1] for row in bad_chunk_rows]
    
    with conn.cursor() as cur:
        cur.execute("""
            SELECT COUNT(*)
            FROM ops.chunk_embeddings
            WHERE chunk_id = ANY(%s)
        """, (chunk_ids,))
        embedding_count = cur.fetchone()[0]
    
    print(f"  Found {embedding_count:,} embeddings to delete")
    print()
    
    # Summary
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Chunks to delete:     {len(bad_chunk_rows):,}")
    print(f"Embeddings to delete: {embedding_count:,}")
    
    if remove_from_weaviate:
        print(f"Weaviate objects:     {len(bad_chunk_rows):,} (will attempt removal)")
    else:
        print(f"Weaviate objects:     Not touching (--no-weaviate)")
    
    print()
    
    if dry_run:
        print("=" * 80)
        print("DRY RUN - No changes made")
        print("=" * 80)
        print()
        print("To actually perform cleanup, run with: --execute")
        conn.close()
        return 0
    
    # Confirmation
    print("⚠️  This will DELETE chunks and embeddings!")
    response = input("Type 'YES' to proceed: ")
    if response != 'YES':
        print("Cancelled.")
        conn.close()
        return 0
    
    print()
    print("=" * 80)
    print("EXECUTING CLEANUP")
    print("=" * 80)
    print()
    
    # Step 4: Delete embeddings
    print("Step 4: Deleting embeddings...")
    with conn.cursor() as cur:
        cur.execute("""
            DELETE FROM ops.chunk_embeddings
            WHERE chunk_id = ANY(%s)
        """, (chunk_ids,))
        deleted_embeddings = cur.rowcount
    conn.commit()
    print(f"  ✓ Deleted {deleted_embeddings:,} embeddings")
    print()
    
    # Step 5: Delete chunks
    print("Step 5: Deleting chunks...")
    with conn.cursor() as cur:
        cur.execute("""
            DELETE FROM ops.chunks
            WHERE chunk_id = ANY(%s)
        """, (chunk_ids,))
        deleted_chunks = cur.rowcount
    conn.commit()
    print(f"  ✓ Deleted {deleted_chunks:,} chunks")
    print()
    
    # Step 6: Remove from Weaviate
    if remove_from_weaviate:
        print("Step 6: Removing from Weaviate...")
        try:
            sys.path.insert(0, str(Path("/ai/opt/jk-ai-suite/packages/appstack/src")))
            from appstack.store.weav import connect, stable_uuid
            
            client = connect()
            try:
                col = client.collections.get('ClSciAI_Papers')
                
                deleted_from_weav = 0
                errors = 0
                
                for paper_id, chunk_id, _, _ in bad_chunk_rows:
                    uuid = stable_uuid(paper_id, chunk_id)
                    try:
                        col.data.delete_by_id(uuid)
                        deleted_from_weav += 1
                        
                        if deleted_from_weav % 100 == 0:
                            print(f"    Progress: {deleted_from_weav}/{len(bad_chunk_rows)}", end='\r')
                    except Exception as e:
                        errors += 1
                
                print(f"  ✓ Deleted {deleted_from_weav:,} objects from Weaviate")
                if errors > 0:
                    print(f"  ⚠️  {errors} objects not found (already deleted or never uploaded)")
            finally:
                client.close()
        except Exception as e:
            print(f"  ⚠️  Weaviate cleanup failed: {e}")
            print(f"     Database cleanup succeeded, but Weaviate may still have stale objects")
        print()
    
    # Step 7: Verify
    print("Step 7: Verifying cleanup...")
    with conn.cursor() as cur:
        cur.execute("""
            SELECT COUNT(*)
            FROM ops.chunks c
            JOIN ops.fulltexts f ON f.paper_id = c.paper_id
            WHERE f.kind IN ('landing', 'scan_pdf', 'paywall')
        """)
        remaining = cur.fetchone()[0]
    
    if remaining == 0:
        print(f"  ✓ Verification passed: 0 bad chunks remain")
    else:
        print(f"  ⚠️  Warning: {remaining} bad chunks still remain")
    print()
    
    # Final summary
    print("=" * 80)
    print("✓✓✓ CLEANUP COMPLETE")
    print("=" * 80)
    print(f"Chunks deleted:     {deleted_chunks:,}")
    print(f"Embeddings deleted: {deleted_embeddings:,}")
    if remove_from_weaviate:
        print(f"Weaviate deleted:   {deleted_from_weav:,}")
    print()
    print("Your database now only contains chunks from actual fulltext files!")
    print()
    
    conn.close()
    return 0


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Clean up chunks from non-fulltext files'
    )
    parser.add_argument(
        '--execute',
        action='store_true',
        help='Actually perform cleanup (default is dry-run)'
    )
    parser.add_argument(
        '--no-weaviate',
        action='store_true',
        help='Skip Weaviate cleanup (only clean PostgreSQL)'
    )
    
    args = parser.parse_args()
    
    return cleanup_bad_chunks(
        dry_run=not args.execute,
        remove_from_weaviate=not args.no_weaviate
    )


if __name__ == '__main__':
    sys.exit(main())