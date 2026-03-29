#!/usr/bin/env python3
"""
Unified fulltext acquisition script for PubMed papers.

This script replaces the old multi-step pipeline (step4-7) with a modern,
modular fulltext acquisition system.

Usage:
    python acquire_fulltext.py [--limit N] [--batch-size N] [--mode new|retry]

Modes:
    new   - (default) Process papers with NO entry in ops.fulltexts
    retry - Process papers without successful fulltext (fulltext_pdf/fulltext_html)

Environment Variables:
    PG_DSN_SCIAI        - PostgreSQL connection string
    WEAVIATE_URL        - Weaviate instance URL
    UNPAYWALL_EMAIL     - Email for Unpaywall API (recommended)
    OPENALEX_EMAIL      - Email for OpenAlex API (optional)
    CORE_API_KEY        - API key for CORE (optional)
    FULLTEXT_STORAGE    - Root directory for fulltext storage
"""
import argparse
import logging
import os
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from acquisition.fulltext import (
    FulltextCoordinatorBuilder,
    FulltextDownloader,
    ContentClassifier,
)
from _infra.config import load_settings

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main entry point"""

    # Parse arguments
    parser = argparse.ArgumentParser(description="Acquire fulltexts for PubMed papers")
    parser.add_argument("--limit", type=int, default=1000,
                       help="Maximum number of papers to process")
    parser.add_argument("--batch-size", type=int, default=100,
                       help="Number of papers to process in each batch")
    parser.add_argument("--mode", choices=["new", "retry"], default="new",
                       help="Selection mode: 'new' for papers with no entry, "
                            "'retry' for papers without successful fulltext")
    args = parser.parse_args()

    # Load configuration
    load_dotenv()
    settings = load_settings()

    PG_DSN = os.getenv("PG_DSN_SCIAI")
    if not PG_DSN:
        logger.error("PG_DSN_SCIAI environment variable not set")
        return 1

    FULLTEXT_STORAGE = Path(
        os.getenv("FULLTEXT_STORAGE",
                 str(settings.paths.data_root / "fulltext"))
    )
    UNPAYWALL_EMAIL = os.getenv("UNPAYWALL_EMAIL")
    OPENALEX_EMAIL = os.getenv("OPENALEX_EMAIL")
    CORE_API_KEY = os.getenv("CORE_API_KEY")

    if not UNPAYWALL_EMAIL:
        logger.warning("UNPAYWALL_EMAIL not set - coverage will be reduced")

    # Initialize components
    logger.info("Initializing fulltext acquisition system...")

    downloader = FulltextDownloader(
        storage_root=FULLTEXT_STORAGE,
        user_agent=os.getenv(
            "HTTP_USER_AGENT",
            "SciAI-Fulltext/1.0 (+https://sciai.example.com)"
        ),
        timeout=(10, 30),
        max_content_size=50 * 1024 * 1024,  # 50MB
    )

    classifier = ContentClassifier(
        html_min_length=30000,
        pdf_min_length=200,
        use_pdftotext=True,
    )

    # Build coordinator
    config = {}
    if UNPAYWALL_EMAIL:
        config["unpaywall_email"] = UNPAYWALL_EMAIL
    if OPENALEX_EMAIL:
        config["openalex_email"] = OPENALEX_EMAIL
    if CORE_API_KEY:
        config["core_api_key"] = CORE_API_KEY

    coordinator = (
        FulltextCoordinatorBuilder()
        .with_structured_strategies(config=config)
        .with_preprint_and_publisher_strategies()
        .with_downloader(downloader)
        .with_classifier(classifier)
        .with_config(
            max_candidates_per_paper=10,
            max_strategies_per_paper=8,
        )
        .build()
    )

    logger.info(f"Coordinator ready with {len(coordinator.strategies)} strategies")

    # Get papers needing fulltext
    logger.info(f"Querying database for papers needing fulltext (mode={args.mode}, limit={args.limit})...")

    # SQL queries for different modes
    QUERY_NEW = """
        SELECT p.paper_id, p.pmid, p.doi, p.title, p.journal,
               p.year, p.pmcid
        FROM pubmed.papers p
        WHERE NOT EXISTS (
            SELECT 1 FROM ops.fulltexts f WHERE f.paper_id = p.paper_id
        )
        ORDER BY p.paper_id DESC
        LIMIT %s
    """

    QUERY_RETRY = """
        SELECT p.paper_id, p.pmid, p.doi, p.title, p.journal,
               p.year, p.pmcid
        FROM pubmed.papers p
        WHERE NOT EXISTS (
            SELECT 1 FROM ops.fulltexts f
            WHERE f.paper_id = p.paper_id
            AND f.kind IN ('fulltext_pdf', 'fulltext_html')
        )
        ORDER BY p.paper_id DESC
        LIMIT %s
    """

    query = QUERY_NEW if args.mode == "new" else QUERY_RETRY

    try:
        with psycopg.connect(PG_DSN) as conn:
            with conn.cursor() as cur:
                cur.execute(query, (args.limit,))

                papers = []
                for row in cur.fetchall():
                    papers.append({
                        "paper_id": row[0],
                        "pmid": row[1],
                        "doi": row[2],
                        "title": row[3],
                        "journal": row[4],
                        "pub_year": row[5],
                        "pmc_id": row[6],
                    })
    except Exception as e:
        logger.error(f"Database query failed: {e}")
        return 1

    if not papers:
        logger.info("No papers need fulltext acquisition")
        return 0

    logger.info(f"Found {len(papers)} papers needing fulltext")

    # Process papers in batches
    logger.info("Starting fulltext acquisition...")
    all_results = []

    # Create mappings from paper_id for database inserts
    paper_id_to_pmid = {p["paper_id"]: p["pmid"] for p in papers}
    paper_id_to_doi = {p["paper_id"]: p.get("doi") for p in papers}
    paper_id_to_pmcid = {p["paper_id"]: p.get("pmc_id") for p in papers}

    for i in range(0, len(papers), args.batch_size):
        batch = papers[i:i + args.batch_size]
        logger.info(f"Processing batch {i // args.batch_size + 1} "
                   f"({len(batch)} papers)...")

        results = coordinator.process_batch(batch)
        all_results.extend(results)

        # Update database
        try:
            with psycopg.connect(PG_DSN) as conn:
                with conn.cursor() as cur:
                    for result in results:
                        if result.success:
                            pmid = paper_id_to_pmid.get(result.paper_id)
                            doi = paper_id_to_doi.get(result.paper_id)
                            pmcid = paper_id_to_pmcid.get(result.paper_id)
                            cur.execute("""
                                INSERT INTO ops.fulltexts
                                (paper_id, pmid, doi, pmcid, kind, path, url, source, sha256, content_type, bytes, updated_at)
                                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, now())
                                ON CONFLICT (paper_id)
                                DO UPDATE SET
                                    pmid = EXCLUDED.pmid,
                                    doi = COALESCE(EXCLUDED.doi, ops.fulltexts.doi),
                                    pmcid = COALESCE(EXCLUDED.pmcid, ops.fulltexts.pmcid),
                                    kind = EXCLUDED.kind,
                                    path = EXCLUDED.path,
                                    url = EXCLUDED.url,
                                    source = EXCLUDED.source,
                                    sha256 = EXCLUDED.sha256,
                                    content_type = EXCLUDED.content_type,
                                    bytes = EXCLUDED.bytes,
                                    updated_at = now()
                            """, (
                                result.paper_id,
                                pmid,
                                doi,
                                pmcid,
                                result.kind.value,
                                str(result.path),
                                result.url,
                                result.source,
                                result.sha256,
                                result.content_type,
                                result.bytes,
                            ))
                    conn.commit()
        except Exception as e:
            logger.error(f"Database update failed: {e}")
            return 1

    # Print statistics
    logger.info("\n" + "=" * 60)
    coordinator.print_statistics()
    classifier.print_statistics()

    # Summary
    success_count = sum(1 for r in all_results if r.success)
    logger.info(f"\nSUMMARY: {success_count}/{len(all_results)} papers acquired")
    logger.info(f"Coverage: {success_count / len(all_results) * 100:.1f}%")

    return 0


if __name__ == "__main__":
    sys.exit(main())
