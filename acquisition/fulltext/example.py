#!/usr/bin/env python3
"""
Example script showing how to use the fulltext acquisition system.

This demonstrates:
1. Basic setup
2. Processing a batch of papers
3. Handling results
4. Integration with PostgreSQL database
"""
import logging
import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

# Import fulltext acquisition components
from acquisition.fulltext import (
    FulltextCoordinatorBuilder,
    FulltextDownloader,
    ContentClassifier,
)


# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main example"""
    
    # Load environment variables
    load_dotenv()
    
    # Configuration
    PG_DSN = os.getenv("PG_DSN_SCIAI")
    FULLTEXT_STORAGE = Path(os.getenv("FULLTEXT_STORAGE_ROOT", "/path/to/fulltext"))
    UNPAYWALL_EMAIL = os.getenv("UNPAYWALL_EMAIL")
    OPENALEX_EMAIL = os.getenv("OPENALEX_EMAIL")
    CORE_API_KEY = os.getenv("CORE_API_KEY")
    
    # Validate configuration
    if not PG_DSN:
        raise RuntimeError("PG_DSN_SCIAI not set")
    if not UNPAYWALL_EMAIL:
        logger.warning("UNPAYWALL_EMAIL not set - Unpaywall strategy will be disabled")
    
    # Create components
    logger.info("Initializing fulltext acquisition system...")
    
    downloader = FulltextDownloader(
        storage_root=FULLTEXT_STORAGE,
        user_agent=os.getenv(
            "HTTP_USER_AGENT",
            "SciAI-Fulltext/1.0 (+https://sciai.example.com)"
        ),
        timeout=(10, 30),
        max_content_size=50 * 1024 * 1024,  # 50MB
        proxies={
            k.lower(): v
            for k, v in os.environ.items()
            if k.upper() in ("HTTP_PROXY", "HTTPS_PROXY")
        }
    )
    
    classifier = ContentClassifier(
        html_min_length=5000,
        pdf_min_length=200,
        use_pdftotext=True,
    )
    
    # Build coordinator with strategies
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
            max_strategies_per_paper=5,
        )
        .build()
    )
    
    logger.info(f"Coordinator initialized with {len(coordinator.strategies)} strategies")
    for strategy in coordinator.strategies:
        logger.info(f"  - {strategy}")
    
    # Get papers from database
    logger.info("Querying database for papers needing fulltext...")
    
    with psycopg.connect(PG_DSN) as conn:
        with conn.cursor() as cur:
            # Query papers without fulltext
            cur.execute("""
                SELECT p.paper_id, p.pmid, p.doi, p.title, p.journal,
                       p.pub_year, p.pmc_id
                FROM pubmed.papers p
                LEFT JOIN ops.fulltexts f ON f.paper_id = p.paper_id
                WHERE f.paper_id IS NULL
                   OR f.kind IN ('landing', 'paywall')
                   OR f.path IS NULL
                ORDER BY p.paper_id DESC
                LIMIT 100
            """)
            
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
    
    if not papers:
        logger.info("No papers need fulltext acquisition")
        return
    
    logger.info(f"Found {len(papers)} papers needing fulltext")
    
    # Process papers
    logger.info("Starting fulltext acquisition...")
    results = coordinator.process_batch(papers)
    
    # Print statistics
    coordinator.print_statistics()
    downloader.print_statistics() if hasattr(downloader, 'print_statistics') else None
    classifier.print_statistics()
    
    # Update database with results
    logger.info("Updating database with results...")
    
    with psycopg.connect(PG_DSN) as conn:
        with conn.cursor() as cur:
            for result in results:
                if result.success:
                    # Update ops.fulltexts
                    cur.execute("""
                        INSERT INTO ops.fulltexts 
                        (paper_id, kind, path, url, source, sha256, updated_at)
                        VALUES (%s, %s, %s, %s, %s, %s, now())
                        ON CONFLICT (paper_id) 
                        DO UPDATE SET
                            kind = EXCLUDED.kind,
                            path = EXCLUDED.path,
                            url = EXCLUDED.url,
                            source = EXCLUDED.source,
                            sha256 = EXCLUDED.sha256,
                            updated_at = now()
                    """, (
                        result.paper_id,
                        result.kind.value,
                        str(result.path),
                        result.url,
                        result.source,
                        result.sha256,
                    ))
                    
                    logger.info(
                        f"✓ Paper {result.paper_id}: {result.kind.value} "
                        f"from {result.source}"
                    )
                else:
                    logger.info(
                        f"✗ Paper {result.paper_id}: {result.failure_reason}"
                    )
            
            conn.commit()
    
    logger.info("Fulltext acquisition complete!")
    
    # Summary
    success_count = sum(1 for r in results if r.success)
    logger.info(f"Summary: {success_count}/{len(results)} papers acquired successfully")


if __name__ == "__main__":
    main()
