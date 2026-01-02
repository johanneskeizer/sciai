#!/usr/bin/env python3
"""
sciai_data_audit.py - Comprehensive data quality audit for SciAI

Creates diagnostic queries and reports on:
1. Paper/chunk relationships
2. Section distribution
3. Garbage detection
4. Vector coverage gaps

Usage:
    python sciai_data_audit.py [--verbose] [--output report.txt]
"""

import sys
from pathlib import Path
import argparse
import logging
from datetime import datetime

# Add appstack to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "packages/appstack/src"))

from appstack.store import db as dbh

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def run_audit(conn, verbose=False):
    """Run complete data audit and return results dict."""
    results = {}
    
    with conn.cursor() as cur:
        
        # ================================================================
        # 1. DISTINCT PAPERS WITH CHUNKS COUNTED
        # ================================================================
        logger.info("Query 1: Papers with chunk counts...")
        
        cur.execute("""
            SELECT 
                COUNT(DISTINCT c.paper_id) as papers_with_chunks,
                COUNT(*) as total_chunks,
                ROUND(AVG(chunk_count), 1) as avg_chunks_per_paper,
                MIN(chunk_count) as min_chunks,
                MAX(chunk_count) as max_chunks
            FROM ops.chunks c
            JOIN (
                SELECT paper_id, COUNT(*) as chunk_count
                FROM ops.chunks
                GROUP BY paper_id
            ) counts ON counts.paper_id = c.paper_id
        """)
        row = cur.fetchone()
        results['papers_chunks'] = {
            'papers_with_chunks': row[0],
            'total_chunks': row[1],
            'avg_chunks_per_paper': float(row[2]) if row[2] else 0,
            'min_chunks': row[3],
            'max_chunks': row[4]
        }
        
        # Distribution of chunk counts
        cur.execute("""
            SELECT 
                CASE 
                    WHEN chunk_count = 1 THEN '1 chunk'
                    WHEN chunk_count BETWEEN 2 AND 5 THEN '2-5 chunks'
                    WHEN chunk_count BETWEEN 6 AND 20 THEN '6-20 chunks'
                    WHEN chunk_count BETWEEN 21 AND 50 THEN '21-50 chunks'
                    WHEN chunk_count > 50 THEN '50+ chunks'
                END as range,
                COUNT(*) as paper_count
            FROM (
                SELECT paper_id, COUNT(*) as chunk_count
                FROM ops.chunks
                GROUP BY paper_id
            ) sub
            GROUP BY 1
            ORDER BY 
                MIN(chunk_count)
        """)
        results['chunk_distribution'] = cur.fetchall()
        
        
        # ================================================================
        # 2. DISTINCT PAPERS WITH SECTIONS DISPLAYED
        # ================================================================
        logger.info("Query 2: Section distribution...")
        
        cur.execute("""
            SELECT 
                s.name as section_name,
                COUNT(DISTINCT s.paper_id) as papers,
                COUNT(c.chunk_id) as chunks,
                ROUND(AVG(LENGTH(c.text)), 0) as avg_text_length
            FROM ops.sections s
            LEFT JOIN ops.chunks c ON c.section_id = s.section_id
            GROUP BY s.name
            ORDER BY chunks DESC
        """)
        results['sections'] = cur.fetchall()
        
        # Papers without sections
        cur.execute("""
            SELECT COUNT(DISTINCT c.paper_id)
            FROM ops.chunks c
            WHERE c.section_id IS NULL
        """)
        results['papers_without_sections'] = cur.fetchone()[0]
        
        # Papers with multiple sections (proper fulltext)
        cur.execute("""
            SELECT COUNT(*)
            FROM (
                SELECT paper_id, COUNT(DISTINCT s.name) as section_count
                FROM ops.sections s
                GROUP BY paper_id
                HAVING COUNT(DISTINCT s.name) > 1
            ) sub
        """)
        results['papers_multi_section'] = cur.fetchone()[0]
        
        
        # ================================================================
        # 3. GARBAGE DETECTION IN CHUNKS
        # ================================================================
        logger.info("Query 3: Garbage detection...")
        
        # Binary/non-text content detection
        cur.execute("""
            SELECT 
                COUNT(*) as garbage_chunks,
                COUNT(DISTINCT paper_id) as affected_papers
            FROM ops.chunks
            WHERE 
                -- Very short chunks (likely garbage)
                LENGTH(text) < 50
                -- OR high ratio of non-alphanumeric characters
                OR (LENGTH(REGEXP_REPLACE(text, '[^a-zA-Z0-9 ]', '', 'g')) * 1.0 / NULLIF(LENGTH(text), 0)) < 0.5
        """)
        row = cur.fetchone()
        results['garbage'] = {
            'garbage_chunks': row[0],
            'affected_papers': row[1]
        }
        
        # Sample garbage chunks
        cur.execute("""
            SELECT 
                c.chunk_id,
                c.paper_id,
                LENGTH(c.text) as text_len,
                LEFT(c.text, 100) as sample,
                s.name as section
            FROM ops.chunks c
            LEFT JOIN ops.sections s ON s.section_id = c.section_id
            WHERE 
                LENGTH(c.text) < 50
                OR (LENGTH(REGEXP_REPLACE(c.text, '[^a-zA-Z0-9 ]', '', 'g')) * 1.0 / NULLIF(LENGTH(c.text), 0)) < 0.5
            ORDER BY LENGTH(c.text) ASC
            LIMIT 20
        """)
        results['garbage_samples'] = cur.fetchall()
        
        # Chunks with excessive special characters
        cur.execute("""
            SELECT COUNT(*)
            FROM ops.chunks
            WHERE 
                text LIKE '%<?xml%'
                OR text LIKE '%<!DOCTYPE%'
                OR text LIKE '%<html%'
                OR text LIKE '%<body%'
        """)
        results['xml_html_chunks'] = cur.fetchone()[0]
        
        
        # ================================================================
        # 4. EMBEDDING COVERAGE ANALYSIS
        # ================================================================
        logger.info("Query 4: Embedding coverage...")
        
        cur.execute("""
            SELECT 
                COUNT(*) as total_chunks,
                COUNT(e.chunk_id) as with_embeddings,
                COUNT(*) - COUNT(e.chunk_id) as missing_embeddings
            FROM ops.chunks c
            LEFT JOIN ops.chunk_embeddings e ON e.chunk_id = c.chunk_id
        """)
        row = cur.fetchone()
        results['embeddings'] = {
            'total_chunks': row[0],
            'with_embeddings': row[1],
            'missing_embeddings': row[2]
        }
        
        
        # ================================================================
        # 5. VECTOR/EMBEDDING GAP ANALYSIS
        # ================================================================
        logger.info("Query 5: Vector coverage gaps...")
        
        # Note: This requires Weaviate query, can't do in pure SQL
        # We'll check PostgreSQL side
        
        cur.execute("""
            SELECT COUNT(*)
            FROM ops.chunk_embeddings e
            WHERE NOT EXISTS (
                SELECT 1 FROM ops.chunks c
                WHERE c.chunk_id = e.chunk_id
            )
        """)
        results['orphan_embeddings'] = cur.fetchone()[0]
        
        
        # ================================================================
        # 6. PAPER METADATA COVERAGE
        # ================================================================
        logger.info("Query 6: Metadata coverage...")
        
        cur.execute("""
            SELECT 
                COUNT(*) as total_papers,
                COUNT(*) FILTER (WHERE abstract IS NOT NULL AND LENGTH(abstract) > 50) as has_abstract,
                COUNT(*) FILTER (WHERE title IS NOT NULL) as has_title,
                COUNT(*) FILTER (WHERE year IS NOT NULL) as has_year,
                COUNT(*) FILTER (WHERE journal IS NOT NULL) as has_journal
            FROM pubmed.papers
        """)
        row = cur.fetchone()
        results['metadata_coverage'] = {
            'total_papers': row[0],
            'has_abstract': row[1],
            'has_title': row[2],
            'has_year': row[3],
            'has_journal': row[4]
        }
        
        # MeSH term coverage - use pmid as the linking column
        cur.execute("""
            SELECT 
                COUNT(DISTINCT pmid) as papers_with_mesh,
                COUNT(*) as total_mesh_associations,
                COUNT(DISTINCT descriptor) as unique_mesh_terms
            FROM pubmed.mesh
        """)
        row = cur.fetchone()
        results['mesh_coverage'] = {
            'papers_with_mesh': row[0] if row[0] else 0,
            'total_associations': row[1] if row[1] else 0,
            'unique_terms': row[2] if row[2] else 0
        }
        
        
        # ================================================================
        # 7. FILE COVERAGE (docs.files)
        # ================================================================
        logger.info("Query 7: File coverage...")
        
        cur.execute("""
            SELECT 
                COUNT(*) as total_files,
                COUNT(*) FILTER (WHERE bytes > 15000) as real_fulltexts,
                COUNT(*) FILTER (WHERE bytes <= 15000) as small_files,
                COUNT(*) FILTER (WHERE kind = 'fulltext_html') as html_fulltexts,
                COUNT(*) FILTER (WHERE kind = 'fulltext_pdf') as pdf_fulltexts,
                COUNT(*) FILTER (WHERE kind IN ('landing', 'paywall', 'scan_pdf')) as bad_files
            FROM ops.fulltexts
        """)
        row = cur.fetchone()
        results['files'] = {
            'total_files': row[0] if row[0] else 0,
            'real_fulltexts': row[1] if row[1] else 0,
            'small_files': row[2] if row[2] else 0,
            'html_fulltexts': row[3] if row[3] else 0,
            'pdf_fulltexts': row[4] if row[4] else 0,
            'bad_files': row[5] if row[5] else 0
        }
        
        
        # ================================================================
        # 8. PAPERS WITH CHUNKS vs PAPERS WITHOUT
        # ================================================================
        logger.info("Query 8: Paper coverage analysis...")
        
        cur.execute("""
            SELECT 
                COUNT(*) as total_papers,
                COUNT(*) FILTER (WHERE has_fulltext_chunks) as with_fulltext_chunks,
                COUNT(*) FILTER (WHERE has_abstract_chunks) as with_abstract_chunks,
                COUNT(*) FILTER (WHERE NOT has_fulltext_chunks AND NOT has_abstract_chunks) as no_chunks
            FROM (
                SELECT 
                    p.paper_id,
                    EXISTS (
                        SELECT 1 FROM ops.chunks c 
                        JOIN ops.sections s ON s.section_id = c.section_id
                        WHERE c.paper_id = p.paper_id 
                        AND s.name NOT IN ('ABSTRACT', 'ABSTRACT_ONLY')
                    ) as has_fulltext_chunks,
                    EXISTS (
                        SELECT 1 FROM ops.chunks c 
                        JOIN ops.sections s ON s.section_id = c.section_id
                        WHERE c.paper_id = p.paper_id 
                        AND s.name IN ('ABSTRACT', 'ABSTRACT_ONLY')
                    ) as has_abstract_chunks
                FROM pubmed.papers p
            ) sub
        """)
        row = cur.fetchone()
        results['paper_coverage'] = {
            'total_papers': row[0],
            'with_fulltext_chunks': row[1],
            'with_abstract_chunks': row[2],
            'no_chunks': row[3]
        }
        
        
        # ================================================================
        # 9. ABSTRACT VECTORIZATION GAP
        # ================================================================
        logger.info("Query 9: Abstract vectorization gap...")
        
        cur.execute("""
            SELECT 
                COUNT(*) as papers_with_abstract,
                COUNT(*) FILTER (WHERE has_abstract_vector) as vectorized,
                COUNT(*) FILTER (WHERE NOT has_abstract_vector) as not_vectorized
            FROM (
                SELECT 
                    p.paper_id,
                    EXISTS (
                        SELECT 1 FROM ops.chunks c 
                        JOIN ops.sections s ON s.section_id = c.section_id
                        WHERE c.paper_id = p.paper_id 
                        AND s.name IN ('ABSTRACT', 'ABSTRACT_ONLY')
                    ) as has_abstract_vector
                FROM pubmed.papers p
                WHERE p.abstract IS NOT NULL AND LENGTH(p.abstract) > 50
            ) sub
        """)
        row = cur.fetchone()
        results['abstract_gap'] = {
            'papers_with_abstract': row[0],
            'vectorized': row[1],
            'not_vectorized': row[2]
        }
        
    return results


def format_report(results):
    """Format results as readable report."""
    lines = []
    lines.append("=" * 80)
    lines.append(f"SCIAI DATA AUDIT REPORT - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 80)
    lines.append("")
    
    # 1. Papers and Chunks
    lines.append("1. PAPERS WITH CHUNKS")
    lines.append("-" * 40)
    pc = results['papers_chunks']
    lines.append(f"   Papers with chunks:    {pc['papers_with_chunks']:,}")
    lines.append(f"   Total chunks:          {pc['total_chunks']:,}")
    lines.append(f"   Avg chunks/paper:      {pc['avg_chunks_per_paper']:.1f}")
    lines.append(f"   Min/Max chunks:        {pc['min_chunks']} / {pc['max_chunks']}")
    lines.append("")
    lines.append("   Chunk distribution:")
    for range_name, count in results['chunk_distribution']:
        lines.append(f"     {range_name or 'Unknown':<15} {count:>8,} papers")
    lines.append("")
    
    # 2. Sections
    lines.append("2. SECTION DISTRIBUTION")
    lines.append("-" * 40)
    lines.append(f"   {'Section':<25} {'Papers':>8} {'Chunks':>8} {'Avg Len':>8}")
    lines.append(f"   {'-'*25} {'-'*8} {'-'*8} {'-'*8}")
    for section, papers, chunks, avg_len in results['sections'][:15]:
        lines.append(f"   {section or 'NULL':<25} {papers:>8,} {chunks:>8,} {int(avg_len or 0):>8}")
    if len(results['sections']) > 15:
        lines.append(f"   ... and {len(results['sections']) - 15} more sections")
    lines.append("")
    lines.append(f"   Papers without sections: {results['papers_without_sections']:,}")
    lines.append(f"   Papers with multi-section: {results['papers_multi_section']:,}")
    lines.append("")
    
    # 3. Garbage Detection
    lines.append("3. GARBAGE DETECTION")
    lines.append("-" * 40)
    g = results['garbage']
    lines.append(f"   Garbage chunks:        {g['garbage_chunks']:,}")
    lines.append(f"   Affected papers:       {g['affected_papers']:,}")
    lines.append(f"   XML/HTML chunks:       {results['xml_html_chunks']:,}")
    lines.append("")
    if results['garbage_samples']:
        lines.append("   Sample garbage chunks:")
        for chunk_id, paper_id, text_len, sample, section in results['garbage_samples'][:5]:
            sample_clean = repr(sample[:50]) if sample else 'NULL'
            lines.append(f"     chunk_id={chunk_id}, paper={paper_id}, len={text_len}, section={section}")
            lines.append(f"       {sample_clean}")
    lines.append("")
    
    # 4. Embedding Coverage
    lines.append("4. EMBEDDING COVERAGE")
    lines.append("-" * 40)
    e = results['embeddings']
    lines.append(f"   Total chunks:          {e['total_chunks']:,}")
    lines.append(f"   With embeddings:       {e['with_embeddings']:,}")
    lines.append(f"   Missing embeddings:    {e['missing_embeddings']:,}")
    lines.append(f"   Orphan embeddings:     {results['orphan_embeddings']:,}")
    lines.append("")
    
    # 5. Metadata Coverage
    lines.append("5. METADATA COVERAGE (pubmed.papers)")
    lines.append("-" * 40)
    m = results['metadata_coverage']
    lines.append(f"   Total papers:          {m['total_papers']:,}")
    lines.append(f"   With abstract:         {m['has_abstract']:,} ({100*m['has_abstract']/m['total_papers']:.1f}%)")
    lines.append(f"   With title:            {m['has_title']:,} ({100*m['has_title']/m['total_papers']:.1f}%)")
    lines.append(f"   With year:             {m['has_year']:,} ({100*m['has_year']/m['total_papers']:.1f}%)")
    lines.append(f"   With journal:          {m['has_journal']:,} ({100*m['has_journal']/m['total_papers']:.1f}%)")
    lines.append("")
    
    # 6. MeSH Coverage
    lines.append("6. MESH COVERAGE")
    lines.append("-" * 40)
    mesh = results['mesh_coverage']
    lines.append(f"   Papers with MeSH:      {mesh['papers_with_mesh']:,}")
    lines.append(f"   Total associations:    {mesh['total_associations']:,}")
    lines.append(f"   Unique MeSH terms:     {mesh['unique_terms']:,}")
    lines.append("")
    
    # 7. File Coverage
    lines.append("7. FILE COVERAGE (ops.fulltexts)")
    lines.append("-" * 40)
    f = results['files']
    lines.append(f"   Total files:           {f['total_files']:,}")
    lines.append(f"   Real fulltexts (>15K): {f['real_fulltexts']:,}")
    lines.append(f"   Small files (<15K):    {f['small_files']:,}")
    lines.append(f"   HTML fulltexts:        {f['html_fulltexts']:,}")
    lines.append(f"   PDF fulltexts:         {f['pdf_fulltexts']:,}")
    lines.append(f"   Bad files:             {f['bad_files']:,}")
    lines.append("")
    
    # 8. Paper Coverage
    lines.append("8. PAPER VECTORIZATION COVERAGE")
    lines.append("-" * 40)
    pc = results['paper_coverage']
    lines.append(f"   Total papers:          {pc['total_papers']:,}")
    lines.append(f"   With fulltext chunks:  {pc['with_fulltext_chunks']:,}")
    lines.append(f"   With abstract chunks:  {pc['with_abstract_chunks']:,}")
    lines.append(f"   No chunks at all:      {pc['no_chunks']:,}")
    lines.append("")
    
    # 9. Abstract Gap
    lines.append("9. ABSTRACT VECTORIZATION GAP")
    lines.append("-" * 40)
    ag = results['abstract_gap']
    lines.append(f"   Papers with abstract:  {ag['papers_with_abstract']:,}")
    lines.append(f"   Already vectorized:    {ag['vectorized']:,}")
    lines.append(f"   NOT vectorized:        {ag['not_vectorized']:,}  ← ACTION NEEDED")
    lines.append("")
    
    # Summary
    lines.append("=" * 80)
    lines.append("SUMMARY & RECOMMENDATIONS")
    lines.append("=" * 80)
    lines.append("")
    
    # Calculate issues
    issues = []
    if results['garbage']['garbage_chunks'] > 0:
        issues.append(f"- {results['garbage']['garbage_chunks']:,} garbage chunks need cleanup")
    if results['embeddings']['missing_embeddings'] > 0:
        issues.append(f"- {results['embeddings']['missing_embeddings']:,} chunks missing embeddings")
    if results['abstract_gap']['not_vectorized'] > 0:
        issues.append(f"- {results['abstract_gap']['not_vectorized']:,} abstracts need vectorization")
    if results['files']['bad_files'] > 0:
        issues.append(f"- {results['files']['bad_files']:,} bad files still in database")
    
    if issues:
        lines.append("ISSUES FOUND:")
        for issue in issues:
            lines.append(f"  {issue}")
    else:
        lines.append("✓ No major issues found")
    
    lines.append("")
    lines.append("=" * 80)
    
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="SciAI Data Audit")
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    parser.add_argument('--output', '-o', help='Output file for report')
    parser.add_argument('--json', action='store_true', help='Output as JSON')
    
    args = parser.parse_args()
    
    logger.info("Starting SciAI Data Audit...")
    
    try:
        conn = dbh.connect()
        results = run_audit(conn, verbose=args.verbose)
        conn.close()
        
        if args.json:
            import json
            output = json.dumps(results, indent=2, default=str)
        else:
            output = format_report(results)
        
        if args.output:
            with open(args.output, 'w') as f:
                f.write(output)
            logger.info(f"Report saved to {args.output}")
        else:
            print(output)
        
        return 0
        
    except Exception as e:
        logger.error(f"Audit failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())