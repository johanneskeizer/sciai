#!/usr/bin/env python3
"""
diagnose_garbage_sources.py - Investigate where garbage chunks come from

This script helps identify:
1. Which publication years have the most garbage
2. Which source directories/batches introduced garbage
3. Which papers are fully garbage vs partially garbage
4. Papers that may need OCR re-processing

Run this BEFORE cleanup to understand the problem scope.

Usage:
    python diagnose_garbage_sources.py
    python diagnose_garbage_sources.py --export-ocr-candidates  # Export list of papers needing OCR
"""

import sys
from pathlib import Path
import argparse
import logging
import csv
from datetime import datetime

# Add appstack to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "packages/appstack/src"))

from appstack.store import db as dbh

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def analyze_by_year(conn):
    """Analyze garbage distribution by publication year."""
    logger.info("\n" + "=" * 70)
    logger.info("GARBAGE BY PUBLICATION YEAR")
    logger.info("=" * 70)
    
    query = """
        SELECT 
            p.year as pub_year,
            COUNT(DISTINCT c.paper_id) as papers,
            COUNT(*) as total_chunks,
            SUM(CASE WHEN c.text LIKE '%%�%%' THEN 1 ELSE 0 END) as garbage_chunks,
            ROUND(100.0 * SUM(CASE WHEN c.text LIKE '%%�%%' THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 1) as garbage_pct
        FROM ops.chunks c
        JOIN pubmed.papers p ON p.paper_id = c.paper_id
        GROUP BY 1
        HAVING SUM(CASE WHEN c.text LIKE '%%�%%' THEN 1 ELSE 0 END) > 0
        ORDER BY garbage_pct DESC
        LIMIT 20
    """
    
    with conn.cursor() as cur:
        cur.execute(query)
        rows = cur.fetchall()
    
    logger.info(f"\n{'Year':<8} {'Papers':>8} {'Chunks':>10} {'Garbage':>10} {'Rate':>8}")
    logger.info("-" * 50)
    
    for year, papers, chunks, garbage, pct in rows:
        marker = " ◀◀" if pct and pct > 50 else ""
        logger.info(f"{year:<8} {papers:>8,} {chunks:>10,} {garbage:>10,} {pct:>7.1f}%{marker}")


def analyze_by_source(conn):
    """Analyze garbage by source directory (batch origin)."""
    logger.info("\n" + "=" * 70)
    logger.info("GARBAGE BY SOURCE DIRECTORY")
    logger.info("=" * 70)
    
    query = """
        SELECT 
            COALESCE(
                REGEXP_REPLACE(f.storage_path, '/[^/]+$', ''),
                REGEXP_REPLACE(f.path, '/[^/]+$', ''),
                'unknown'
            ) as source_dir,
            COUNT(DISTINCT c.paper_id) as papers,
            COUNT(*) as total_chunks,
            SUM(CASE WHEN c.text LIKE '%%�%%' THEN 1 ELSE 0 END) as garbage_chunks,
            ROUND(100.0 * SUM(CASE WHEN c.text LIKE '%%�%%' THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 1) as garbage_pct
        FROM ops.chunks c
        JOIN docs.files f ON f.paper_id::bigint = c.paper_id
        GROUP BY 1
        HAVING SUM(CASE WHEN c.text LIKE '%%�%%' THEN 1 ELSE 0 END) > 0
        ORDER BY garbage_chunks DESC
        LIMIT 15
    """
    
    with conn.cursor() as cur:
        cur.execute(query)
        rows = cur.fetchall()
    
    if not rows:
        logger.info("  (No source directory data available)")
        return
    
    logger.info(f"\n{'Source Directory':<50} {'Papers':>8} {'Garbage':>10} {'Rate':>8}")
    logger.info("-" * 80)
    
    for source, papers, chunks, garbage, pct in rows:
        # Truncate long paths
        source_display = source[-47] + "..." if len(source) > 50 else source
        logger.info(f"{source_display:<50} {papers:>8,} {garbage:>10,} {pct:>7.1f}%")


def categorize_papers(conn):
    """Categorize papers by garbage severity."""
    logger.info("\n" + "=" * 70)
    logger.info("PAPERS BY GARBAGE SEVERITY")
    logger.info("=" * 70)
    
    query = """
        WITH paper_garbage AS (
            SELECT 
                c.paper_id,
                COUNT(*) as total_chunks,
                SUM(CASE WHEN c.text LIKE '%%�%%' THEN 1 ELSE 0 END) as garbage_chunks,
                ROUND(100.0 * SUM(CASE WHEN c.text LIKE '%%�%%' THEN 1 ELSE 0 END) / COUNT(*), 1) as garbage_pct
            FROM ops.chunks c
            GROUP BY c.paper_id
        )
        SELECT 
            CASE 
                WHEN garbage_pct = 100 THEN 'fully_garbage'
                WHEN garbage_pct >= 50 THEN 'mostly_garbage'
                WHEN garbage_pct > 0 THEN 'some_garbage'
                ELSE 'clean'
            END as category,
            COUNT(*) as paper_count,
            SUM(total_chunks) as total_chunks,
            SUM(garbage_chunks) as garbage_chunks
        FROM paper_garbage
        GROUP BY 1
        ORDER BY 1
    """
    
    with conn.cursor() as cur:
        cur.execute(query)
        rows = cur.fetchall()
    
    logger.info(f"\n{'Category':<20} {'Papers':>10} {'Chunks':>12} {'Garbage':>12}")
    logger.info("-" * 60)
    
    for cat, papers, chunks, garbage in rows:
        logger.info(f"{cat:<20} {papers:>10,} {chunks:>12,} {garbage:>12,}")


def find_worst_papers(conn, limit=20):
    """Find papers with highest garbage ratios."""
    logger.info("\n" + "=" * 70)
    logger.info(f"TOP {limit} WORST PAPERS (highest garbage ratio)")
    logger.info("=" * 70)
    
    query = """
        SELECT 
            c.paper_id, 
            p.pmid, 
            LEFT(p.title, 60) as title,
            COUNT(*) as total_chunks,
            SUM(CASE WHEN c.text LIKE '%%�%%' OR LENGTH(c.text) < 50 THEN 1 ELSE 0 END) as garbage_chunks,
            ROUND(100.0 * SUM(CASE WHEN c.text LIKE '%%�%%' OR LENGTH(c.text) < 50 THEN 1 ELSE 0 END) / COUNT(*), 1) as garbage_pct
        FROM ops.chunks c
        JOIN pubmed.papers p ON p.paper_id = c.paper_id
        GROUP BY c.paper_id, p.pmid, p.title
        HAVING SUM(CASE WHEN c.text LIKE '%%�%%' OR LENGTH(c.text) < 50 THEN 1 ELSE 0 END) > 0
        ORDER BY garbage_pct DESC, total_chunks DESC
        LIMIT %s
    """
    
    with conn.cursor() as cur:
        cur.execute(query, (limit,))
        rows = cur.fetchall()
    
    logger.info(f"\n{'PMID':<12} {'Chunks':>8} {'Garbage':>8} {'Rate':>7}  Title")
    logger.info("-" * 100)
    
    for paper_id, pmid, title, chunks, garbage, pct in rows:
        title_display = title[:55] + "..." if len(title) > 58 else title
        logger.info(f"{pmid:<12} {chunks:>8} {garbage:>8} {pct:>6.1f}%  {title_display}")


def export_ocr_candidates(conn, output_file: str = "papers_needing_ocr.csv"):
    """Export list of papers that need OCR re-processing."""
    logger.info("\n" + "=" * 70)
    logger.info("EXPORTING OCR CANDIDATES")
    logger.info("=" * 70)
    
    query = """
        WITH paper_garbage AS (
            SELECT 
                c.paper_id,
                COUNT(*) as total_chunks,
                SUM(CASE WHEN c.text LIKE '%%�%%' THEN 1 ELSE 0 END) as garbage_chunks,
                ROUND(100.0 * SUM(CASE WHEN c.text LIKE '%%�%%' THEN 1 ELSE 0 END) / COUNT(*), 1) as garbage_pct
            FROM ops.chunks c
            GROUP BY c.paper_id
        )
        SELECT 
            pg.paper_id,
            p.pmid,
            p.title,
            p.year as pub_year,
            f.storage_path,
            pg.total_chunks,
            pg.garbage_chunks,
            pg.garbage_pct,
            CASE 
                WHEN pg.garbage_pct = 100 THEN 'fully_garbage'
                WHEN pg.garbage_pct >= 50 THEN 'mostly_garbage'
                ELSE 'some_garbage'
            END as category
        FROM paper_garbage pg
        JOIN pubmed.papers p ON p.paper_id = pg.paper_id
        LEFT JOIN docs.files f ON f.paper_id::bigint = pg.paper_id
        WHERE pg.garbage_pct >= 50
        ORDER BY pg.garbage_pct DESC, pg.garbage_chunks DESC
    """
    
    with conn.cursor() as cur:
        cur.execute(query)
        rows = cur.fetchall()
        columns = [desc[0] for desc in cur.description]
    
    with open(output_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)
    
    logger.info(f"  Exported {len(rows):,} papers to {output_file}")
    logger.info(f"  These papers have ≥50% garbage chunks and may need OCR re-processing")
    
    # Summary
    fully = sum(1 for r in rows if r[-1] == 'fully_garbage')
    mostly = sum(1 for r in rows if r[-1] == 'mostly_garbage')
    logger.info(f"\n  Breakdown:")
    logger.info(f"    Fully garbage (100%):   {fully:,} papers")
    logger.info(f"    Mostly garbage (≥50%):  {mostly:,} papers")


def check_chunk_per_paper_distribution(conn):
    """Check if papers are under-chunked (extraction failure)."""
    logger.info("\n" + "=" * 70)
    logger.info("CHUNKS PER PAPER DISTRIBUTION")
    logger.info("=" * 70)
    
    query = """
        WITH chunk_counts AS (
            SELECT 
                f.paper_id,
                COUNT(c.chunk_id) as chunk_count,
                MAX(f.bytes) / 1024.0 as file_size_kb
            FROM docs.files f
            LEFT JOIN ops.chunks c ON c.paper_id = f.paper_id::bigint
            WHERE f.storage_path IS NOT NULL
            GROUP BY f.paper_id
        ),
        bucketed AS (
            SELECT 
                CASE 
                    WHEN chunk_count = 0 THEN '0 chunks'
                    WHEN chunk_count = 1 THEN '1 chunk'
                    WHEN chunk_count <= 5 THEN '2-5 chunks'
                    WHEN chunk_count <= 10 THEN '6-10 chunks'
                    WHEN chunk_count <= 20 THEN '11-20 chunks'
                    WHEN chunk_count <= 50 THEN '21-50 chunks'
                    ELSE '50+ chunks'
                END as bucket,
                CASE 
                    WHEN chunk_count = 0 THEN 1
                    WHEN chunk_count = 1 THEN 2
                    WHEN chunk_count <= 5 THEN 3
                    WHEN chunk_count <= 10 THEN 4
                    WHEN chunk_count <= 20 THEN 5
                    WHEN chunk_count <= 50 THEN 6
                    ELSE 7
                END as sort_order,
                file_size_kb
            FROM chunk_counts
        )
        SELECT 
            bucket,
            COUNT(*) as paper_count,
            ROUND(AVG(file_size_kb), 0) as avg_file_kb
        FROM bucketed
        GROUP BY bucket, sort_order
        ORDER BY sort_order
    """
    
    with conn.cursor() as cur:
        cur.execute(query)
        rows = cur.fetchall()
    
    logger.info(f"\n{'Bucket':<15} {'Papers':>10} {'Avg File KB':>12}")
    logger.info("-" * 40)
    
    for bucket, papers, avg_kb in rows:
        avg_display = f"{avg_kb:,.0f}" if avg_kb else "N/A"
        logger.info(f"{bucket:<15} {papers:>10,} {avg_display:>12}")
    
    logger.info("\n  💡 Papers with 1-5 chunks but large files may have PDF extraction issues")

def main():
    parser = argparse.ArgumentParser(
        description="Diagnose garbage chunk sources"
    )
    
    parser.add_argument('--export-ocr-candidates', action='store_true',
                        help='Export list of papers needing OCR to CSV')
    parser.add_argument('--output', type=str, default='papers_needing_ocr.csv',
                        help='Output file for OCR candidates')
    
    args = parser.parse_args()
    
    logger.info("=" * 70)
    logger.info("GARBAGE SOURCE DIAGNOSIS")
    logger.info(f"Run time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 70)
    
    try:
        conn = dbh.connect()
        
        # Run all analyses
        analyze_by_year(conn)
        analyze_by_source(conn)
        categorize_papers(conn)
        check_chunk_per_paper_distribution(conn)
        find_worst_papers(conn)
        
        if args.export_ocr_candidates:
            export_ocr_candidates(conn, args.output)
        
        logger.info("\n" + "=" * 70)
        logger.info("DIAGNOSIS COMPLETE")
        logger.info("=" * 70)
        logger.info("\nRecommended next steps:")
        logger.info("  1. Review the year/source patterns above")
        logger.info("  2. Run: python cleanup_garbage_unified.py --dry-run")
        logger.info("  3. If acceptable, run: python cleanup_garbage_unified.py --execute --weaviate")
        logger.info("  4. Consider OCR pipeline for fully_garbage papers")
        
        return 0
        
    except Exception as e:
        logger.error(f"Diagnosis failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    finally:
        if 'conn' in locals():
            conn.close()


if __name__ == "__main__":
    sys.exit(main())