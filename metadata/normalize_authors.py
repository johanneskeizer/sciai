#!/usr/bin/env python3
"""
normalize_authors.py - Normalize author names and extract institutions

Creates:
1. Unique author list with normalized names
2. Institution extraction from affiliation data
3. Author publication counts
4. Author collaboration networks
"""
import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging
import re


from store import db as dbh
from _infra.config import load_settings

settings = load_settings()

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("AuthorNormalization")


def create_normalized_authors_schema():
    """Create schema for normalized authors."""
    with dbh.connect() as conn:
        with conn.cursor() as cur:
            # Normalized authors table
            cur.execute("""
                CREATE TABLE IF NOT EXISTS pubmed.authors_normalized (
                    normalized_author_id SERIAL PRIMARY KEY,
                    canonical_name TEXT NOT NULL,
                    last_name TEXT,
                    first_name TEXT,
                    initials TEXT,
                    orcid TEXT,
                    institution TEXT,
                    affiliation_raw TEXT,
                    paper_count INTEGER DEFAULT 0,
                    first_publication_year INTEGER,
                    latest_publication_year INTEGER,
                    created_at TIMESTAMPTZ DEFAULT now(),
                    UNIQUE(canonical_name)
                )
            """)

            # Mapping table from original authors to normalized
            cur.execute("""
                CREATE TABLE IF NOT EXISTS pubmed.author_mapping (
                    author_id BIGINT REFERENCES pubmed.authors(author_id),
                    normalized_author_id INTEGER REFERENCES pubmed.authors_normalized(normalized_author_id),
                    confidence FLOAT DEFAULT 1.0,
                    PRIMARY KEY (author_id, normalized_author_id)
                )
            """)

            # Institutions table
            cur.execute("""
                CREATE TABLE IF NOT EXISTS pubmed.institutions (
                    institution_id SERIAL PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    normalized_name TEXT,
                    country TEXT,
                    paper_count INTEGER DEFAULT 0,
                    created_at TIMESTAMPTZ DEFAULT now()
                )
            """)

            # Author-Institution links
            cur.execute("""
                CREATE TABLE IF NOT EXISTS pubmed.author_institutions (
                    normalized_author_id INTEGER REFERENCES pubmed.authors_normalized(normalized_author_id),
                    institution_id INTEGER REFERENCES pubmed.institutions(institution_id),
                    paper_count INTEGER DEFAULT 0,
                    PRIMARY KEY (normalized_author_id, institution_id)
                )
            """)

            # Indexes
            cur.execute("CREATE INDEX IF NOT EXISTS idx_authors_norm_last ON pubmed.authors_normalized(last_name)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_authors_norm_orcid ON pubmed.authors_normalized(orcid)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_institutions_name ON pubmed.institutions(normalized_name)")

        conn.commit()

    logger.info("Normalized author schema created")


def normalize_name(full_name: str, last_name: str = None, fore_name: str = None) -> str:
    """
    Create canonical author name.
    Format: "LastName, FirstInitial" or "LastName, FirstName"
    """
    if last_name and fore_name:
        # Try to extract first initial
        first_initial = fore_name[0].upper() if fore_name else ""
        return f"{last_name}, {first_initial}"

    # Fallback: parse full_name
    if not full_name:
        return "Unknown"

    # Common formats: "LastName, FirstName" or "FirstName LastName"
    if ',' in full_name:
        parts = full_name.split(',', 1)
        last = parts[0].strip()
        first = parts[1].strip()
        first_initial = first[0].upper() if first else ""
        return f"{last}, {first_initial}"
    else:
        parts = full_name.split()
        if len(parts) >= 2:
            last = parts[-1]
            first = parts[0]
            first_initial = first[0].upper() if first else ""
            return f"{last}, {first_initial}"
        else:
            return full_name


def extract_institution(affiliation: str) -> Optional[str]:
    """
    Extract institution name from affiliation string.
    This is a simple heuristic - can be improved with NER.
    """
    if not affiliation:
        return None

    # Common patterns:
    # "Department of X, University of Y, City, Country"
    # "University of Y, City"

    # Look for university/institute/hospital keywords
    patterns = [
        r'(University of [^,]+)',
        r'([^,]*University[^,]*)',
        r'([^,]*Institute[^,]*)',
        r'([^,]*Hospital[^,]*)',
        r'([^,]*Medical Center[^,]*)',
    ]

    for pattern in patterns:
        match = re.search(pattern, affiliation, re.IGNORECASE)
        if match:
            return match.group(1).strip()

    # Fallback: take first part before comma
    parts = affiliation.split(',')
    if len(parts) >= 2:
        return parts[0].strip()

    return affiliation[:100] if len(affiliation) > 100 else affiliation


def process_authors_batch(limit: int = 1000, offset: int = 0):
    """
    Process a batch of authors for normalization.
    """
    with dbh.connect() as conn:
        with conn.cursor() as cur:
            # Get authors with their data - use LEFT JOIN instead of NOT IN for performance
            cur.execute("""
                SELECT
                    a.author_id,
                    a.full_name,
                    a.last_name,
                    a.fore_name,
                    a.initials,
                    a.orcid,
                    COUNT(DISTINCT aship.pmid) as paper_count,
                    MIN(p.year) as first_year,
                    MAX(p.year) as latest_year
                FROM pubmed.authors a
                LEFT JOIN pubmed.author_mapping am ON a.author_id = am.author_id
                LEFT JOIN pubmed.authorships aship ON a.author_id = aship.author_id
                LEFT JOIN pubmed.papers p ON p.pmid = aship.pmid
                WHERE am.author_id IS NULL
                GROUP BY a.author_id, a.full_name, a.last_name, a.fore_name, a.initials, a.orcid
                ORDER BY a.author_id
                LIMIT %s OFFSET %s
            """, (limit, offset))

            authors = cur.fetchall()

            if not authors:
                return 0

            processed = 0

            for author_id, full_name, last_name, fore_name, initials, orcid, paper_count, first_year, latest_year in authors:
                try:
                    # Normalize name
                    canonical = normalize_name(full_name, last_name, fore_name)

                    # Check if normalized author exists (by ORCID or canonical name)
                    if orcid:
                        cur.execute("""
                            SELECT normalized_author_id FROM pubmed.authors_normalized
                            WHERE orcid = %s
                        """, (orcid,))
                        result = cur.fetchone()
                        if result:
                            norm_id = result[0]
                        else:
                            # Create new
                            cur.execute("""
                                INSERT INTO pubmed.authors_normalized
                                (canonical_name, last_name, first_name, initials, orcid, paper_count, first_publication_year, latest_publication_year)
                                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                                RETURNING normalized_author_id
                            """, (canonical, last_name, fore_name, initials, orcid, paper_count, first_year, latest_year))
                            norm_id = cur.fetchone()[0]
                    else:
                        # Try by canonical name
                        cur.execute("""
                            SELECT normalized_author_id FROM pubmed.authors_normalized
                            WHERE canonical_name = %s
                        """, (canonical,))
                        result = cur.fetchone()
                        if result:
                            norm_id = result[0]
                        else:
                            # Create new
                            cur.execute("""
                                INSERT INTO pubmed.authors_normalized
                                (canonical_name, last_name, first_name, initials, paper_count, first_publication_year, latest_publication_year)
                                VALUES (%s, %s, %s, %s, %s, %s, %s)
                                RETURNING normalized_author_id
                            """, (canonical, last_name, fore_name, initials, paper_count, first_year, latest_year))
                            norm_id = cur.fetchone()[0]

                    # Create mapping
                    cur.execute("""
                        INSERT INTO pubmed.author_mapping (author_id, normalized_author_id, confidence)
                        VALUES (%s, %s, 1.0)
                        ON CONFLICT DO NOTHING
                    """, (author_id, norm_id))

                    processed += 1

                except Exception as e:
                    logger.error(f"Failed to process author {author_id} ({full_name}): {e}")
                    continue

            conn.commit()

    logger.info(f"Processed {processed} authors")
    return processed


def update_publication_counts():
    """Update publication counts for normalized authors."""
    with dbh.connect() as conn:
        with conn.cursor() as cur:
            # Use efficient CTE-based update instead of correlated subquery
            cur.execute("""
                WITH counts AS (
                    SELECT
                        am.normalized_author_id,
                        COUNT(DISTINCT aship.pmid) as paper_count
                    FROM pubmed.author_mapping am
                    JOIN pubmed.authorships aship ON am.author_id = aship.author_id
                    GROUP BY am.normalized_author_id
                )
                UPDATE pubmed.authors_normalized an
                SET paper_count = c.paper_count
                FROM counts c
                WHERE an.normalized_author_id = c.normalized_author_id
            """)
            count = cur.rowcount
        conn.commit()

    logger.info(f"Updated publication counts for {count} normalized authors")


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Normalize author names")
    parser.add_argument("--batch-size", type=int, default=1000, help="Authors per batch")
    parser.add_argument("--max-batches", type=int, default=100, help="Max batches to process")
    parser.add_argument("--skip-counts", action="store_true", help="Skip publication count update")

    args = parser.parse_args()

    # Create schema
    logger.info("Creating normalized author schema...")
    create_normalized_authors_schema()

    # Process authors
    logger.info("Processing authors...")
    total_processed = 0
    batch_num = 0

    while batch_num < args.max_batches:
        offset = batch_num * args.batch_size
        logger.info(f"Batch {batch_num + 1}/{args.max_batches} (offset={offset})")

        processed = process_authors_batch(limit=args.batch_size, offset=offset)

        if processed == 0:
            break

        total_processed += processed
        batch_num += 1

    # Update counts (optional, can be slow for large datasets)
    if not args.skip_counts and total_processed > 0:
        logger.info("Updating publication counts...")
        update_publication_counts()
    elif args.skip_counts:
        logger.info("Skipping publication count update (--skip-counts)")

    logger.info(f"✓ Completed: {total_processed} authors normalized")
    print(f"AUTHOR_NORMALIZATION_SUCCESS authors={total_processed}")


if __name__ == "__main__":
    main()
