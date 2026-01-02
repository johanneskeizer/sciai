#!/usr/bin/env python3
"""
normalize_mesh_terms.py - Extract and normalize MeSH terms

This script extracts unique MeSH descriptors from pubmed.mesh junction table
and creates normalized records in pubmed.mesh_terms table.

Usage:
    python normalize_mesh_terms.py [--limit N] [--force]
"""
import sys
from pathlib import Path
import argparse
import logging


from store import db as dbh

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("NormalizeMeSH")


def create_mesh_terms_table(conn):
    """Create mesh_terms table if it doesn't exist"""
    with conn.cursor() as cur:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS pubmed.mesh_terms (
                mesh_id SERIAL PRIMARY KEY,
                descriptor TEXT UNIQUE NOT NULL,
                paper_count INT DEFAULT 0,
                created_at TIMESTAMPTZ DEFAULT now(),
                updated_at TIMESTAMPTZ DEFAULT now()
            );

            CREATE INDEX IF NOT EXISTS idx_mesh_terms_descriptor
            ON pubmed.mesh_terms(descriptor);

            CREATE INDEX IF NOT EXISTS idx_mesh_terms_paper_count
            ON pubmed.mesh_terms(paper_count DESC);
        """)
    conn.commit()
    logger.info("✓ mesh_terms table ready")


def extract_mesh_terms(conn, limit=None, force=False):
    """Extract unique MeSH descriptors from mesh table"""

    with conn.cursor() as cur:
        # Get statistics
        cur.execute("SELECT COUNT(DISTINCT descriptor) FROM pubmed.mesh")
        total_unique = cur.fetchone()[0]

        cur.execute("SELECT COUNT(*) FROM pubmed.mesh_terms")
        already_normalized = cur.fetchone()[0]

        logger.info(f"MeSH junction table: {total_unique:,} unique descriptors")
        logger.info(f"MeSH terms table: {already_normalized:,} normalized terms")

        if already_normalized >= total_unique and not force:
            logger.info("✓ All MeSH terms already normalized")
            return 0

        # Extract unique descriptors with paper counts
        logger.info("Extracting unique MeSH descriptors...")

        query = """
            INSERT INTO pubmed.mesh_terms (descriptor, paper_count)
            SELECT
                descriptor,
                COUNT(DISTINCT pmid) as paper_count
            FROM pubmed.mesh
            WHERE descriptor IS NOT NULL AND descriptor != ''
            GROUP BY descriptor
            ON CONFLICT (descriptor)
            DO UPDATE SET
                paper_count = EXCLUDED.paper_count,
                updated_at = now()
        """

        if limit:
            query += f" LIMIT {limit}"

        cur.execute(query)
        inserted = cur.rowcount

    conn.commit()

    logger.info(f"✓ Processed {inserted:,} MeSH terms")
    return inserted


def update_statistics(conn):
    """Update paper counts for existing terms"""
    with conn.cursor() as cur:
        logger.info("Updating paper counts...")

        cur.execute("""
            UPDATE pubmed.mesh_terms mt
            SET paper_count = subq.cnt,
                updated_at = now()
            FROM (
                SELECT descriptor, COUNT(DISTINCT pmid) as cnt
                FROM pubmed.mesh
                GROUP BY descriptor
            ) subq
            WHERE mt.descriptor = subq.descriptor
              AND mt.paper_count != subq.cnt
        """)

        updated = cur.rowcount

    conn.commit()

    if updated > 0:
        logger.info(f"✓ Updated {updated:,} term counts")
    else:
        logger.info("✓ All counts up to date")


def get_statistics(conn):
    """Display statistics"""
    with conn.cursor() as cur:
        # Overall stats
        cur.execute("""
            SELECT
                COUNT(*) as total_terms,
                SUM(paper_count) as total_associations,
                AVG(paper_count) as avg_papers_per_term,
                MAX(paper_count) as max_papers
            FROM pubmed.mesh_terms
        """)
        total, associations, avg, max_papers = cur.fetchone()

        # Top terms
        cur.execute("""
            SELECT descriptor, paper_count
            FROM pubmed.mesh_terms
            ORDER BY paper_count DESC
            LIMIT 10
        """)
        top_terms = cur.fetchall()

    logger.info("\n" + "="*60)
    logger.info("MESH TERMS STATISTICS")
    logger.info("="*60)
    logger.info(f"Total unique terms: {total:,}")
    logger.info(f"Total associations: {associations:,}")
    logger.info(f"Average papers per term: {avg:.1f}")
    logger.info(f"Most used term: {max_papers:,} papers")
    logger.info("\nTop 10 MeSH Terms:")
    for i, (descriptor, count) in enumerate(top_terms, 1):
        logger.info(f"  {i:2d}. {descriptor:<40} ({count:,} papers)")
    logger.info("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Extract and normalize MeSH terms from junction table"
    )
    parser.add_argument(
        '--limit',
        type=int,
        help='Limit number of terms to process (for testing)'
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='Force reprocessing of all terms'
    )
    parser.add_argument(
        '--update-counts',
        action='store_true',
        help='Update paper counts for existing terms'
    )
    parser.add_argument(
        '--stats-only',
        action='store_true',
        help='Only display statistics, no processing'
    )

    args = parser.parse_args()

    logger.info("="*60)
    logger.info("MeSH Term Normalization")
    logger.info("="*60 + "\n")

    try:
        conn = dbh.connect()

        # Create table if needed
        if not args.stats_only:
            create_mesh_terms_table(conn)

        # Process terms
        if args.stats_only:
            get_statistics(conn)
        elif args.update_counts:
            update_statistics(conn)
            get_statistics(conn)
        else:
            inserted = extract_mesh_terms(conn, limit=args.limit, force=args.force)

            if inserted > 0:
                update_statistics(conn)

            get_statistics(conn)

        logger.info("✓ MeSH term normalization complete\n")
        return 0

    except Exception as e:
        logger.error(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1

    finally:
        if 'conn' in locals():
            conn.close()


if __name__ == "__main__":
    exit(main())
