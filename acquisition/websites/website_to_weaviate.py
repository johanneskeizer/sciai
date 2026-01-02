#!/usr/bin/env python3
"""
website_to_weaviate.py - Fetch fulltext and sync to Weaviate ClSciAI_Misc

This script:
1. Queries articles without fulltext from PostgreSQL
2. Fetches fulltext content from article URLs
3. Generates embeddings from fulltext
4. Uploads to Weaviate ClSciAI_Misc collection with source='website'
5. Updates PostgreSQL tracking status

Usage:
    python website_to_weaviate.py [--limit N] [--batch-size N] [--retry-failed]
"""
from _infra.config import load_settings
import os
import sys
import json
import logging
import hashlib
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
import psycopg
from psycopg.rows import dict_row
from dotenv import load_dotenv, find_dotenv
import requests
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
import weaviate
import time
import argparse


# Import unified misc module
from misc_weaviate import (
    ensure_misc_collection,
    upload_misc_content,
    MISC_COLLECTION
)

settings = load_settings()

# ---------- Configuration ----------
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "pritamdeka/S-PubMedBert-MS-MARCO")

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("WebsiteToWeaviate")

# ---------- Environment Setup ----------
def load_env():
    found = find_dotenv(filename=".env", usecwd=True)
    if found:
        load_dotenv(found, override=False)

    if not os.getenv("PG_DSN_SCIAI") and not os.getenv("PG_DSN"):
        proj = Path(__file__).resolve().parents[3]
        alt = proj / "infrastructure/.env"
        if alt.exists():
            load_dotenv(alt, override=False)

    dsn = os.getenv("PG_DSN_SCIAI") or os.getenv("PG_DSN")
    if not dsn:
        raise RuntimeError("PG_DSN_SCIAI or PG_DSN not set")
    return dsn

load_env()
PG_DSN = os.getenv("PG_DSN_SCIAI") or os.getenv("PG_DSN")

# ---------- Fulltext Fetcher ----------
class FulltextFetcher:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        })

    def fetch_fulltext(self, url: str) -> Dict[str, Any]:
        """
        Fetch full article content from URL.
        Returns: {success, fulltext, word_count, error}
        """
        try:
            response = self.session.get(url, timeout=30, allow_redirects=True)
            response.raise_for_status()

            soup = BeautifulSoup(response.content, 'html.parser')

            # Remove unwanted elements
            for element in soup.find_all(['script', 'style', 'nav', 'header', 'footer', 'aside', 'iframe']):
                element.decompose()

            # Try multiple content extraction strategies
            content = self._extract_content(soup)

            if not content or len(content.strip()) < 100:
                return {
                    'success': False,
                    'fulltext': None,
                    'word_count': 0,
                    'error': 'No substantial content found'
                }

            # Clean content
            content = self._clean_content(content)
            word_count = len(content.split())

            return {
                'success': True,
                'fulltext': content,
                'word_count': word_count,
                'error': None
            }

        except requests.exceptions.Timeout:
            return {'success': False, 'fulltext': None, 'word_count': 0, 'error': 'Timeout'}
        except requests.exceptions.RequestException as e:
            return {'success': False, 'fulltext': None, 'word_count': 0, 'error': f'Request failed: {e}'}
        except Exception as e:
            return {'success': False, 'fulltext': None, 'word_count': 0, 'error': f'Parse error: {e}'}

    def _extract_content(self, soup: BeautifulSoup) -> str:
        """Extract main content from HTML"""
        content_selectors = [
            'article',
            '[role="main"]',
            '.article-content',
            '.post-content',
            '.entry-content',
            '.content',
            'main',
            '#content',
        ]

        for selector in content_selectors:
            element = soup.select_one(selector)
            if element:
                text = element.get_text(separator=' ', strip=True)
                if len(text) > 200:
                    return text

        # Fallback: get all paragraphs
        paragraphs = soup.find_all('p')
        if paragraphs:
            text = ' '.join(p.get_text(strip=True) for p in paragraphs)
            return text

        # Last resort: body text
        body = soup.find('body')
        if body:
            return body.get_text(separator=' ', strip=True)

        return ""

    def _clean_content(self, text: str) -> str:
        """Clean and normalize text content"""
        import re

        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)

        # Remove common junk patterns
        text = re.sub(r'Cookie (?:Policy|Settings|Notice).*?(?:\.|$)', '', text, flags=re.IGNORECASE)
        text = re.sub(r'Accept (?:All )?Cookies.*?(?:\.|$)', '', text, flags=re.IGNORECASE)
        text = re.sub(r'We use cookies.*?(?:\.|$)', '', text, flags=re.IGNORECASE)

        # Trim to reasonable length (100k chars = ~20k words)
        if len(text) > 100000:
            text = text[:100000] + "... [truncated]"

        return text.strip()


# ---------- Content Embedder ----------
class ContentEmbedder:
    def __init__(self, model_name: str = EMBED_MODEL_NAME):
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        logger.info("Embedding model loaded")

    def embed(self, text: str) -> List[float]:
        """Generate embedding vector for text"""
        # Truncate to ~8000 chars (~512 tokens) for embedding
        if len(text) > 8000:
            text = text[:8000]
        return self.model.encode(text).tolist()


# ---------- Database Functions ----------
def fetch_articles_for_processing(conn, limit: int, retry_failed: bool = False) -> List[Dict]:
    """Fetch articles that need fulltext fetching"""
    with conn.cursor(row_factory=dict_row) as cur:
        where_clause = "a.fulltext_fetched = false"
        if not retry_failed:
            where_clause += " AND (a.fetch_attempts < 3 OR a.fetch_attempts IS NULL)"

        query = f"""
            SELECT
                a.id,
                a.title,
                a.url,
                a.publication_date,
                a.discovered_at,
                a.fetch_attempts,
                w.id as website_id,
                w.name as website_name,
                w.url as website_url,
                w.type as website_type,
                w.priority
            FROM website_monitoring.articles a
            JOIN website_monitoring.websites w ON w.id = a.website_id
            WHERE {where_clause}
            ORDER BY w.priority DESC, a.discovered_at DESC
            LIMIT %s
        """

        cur.execute(query, (limit,))
        return cur.fetchall()


def update_article_fulltext_status(conn, article_id: int, success: bool,
                                  word_count: int = 0, error: Optional[str] = None):
    """Update article fulltext fetch status"""
    with conn.cursor() as cur:
        if success:
            cur.execute("""
                UPDATE website_monitoring.articles
                SET fulltext_fetched = true,
                    fulltext_fetched_at = now(),
                    fulltext_word_count = %s,
                    fetch_attempts = fetch_attempts + 1,
                    fetch_error = NULL
                WHERE id = %s
            """, (word_count, article_id))
        else:
            cur.execute("""
                UPDATE website_monitoring.articles
                SET fetch_attempts = fetch_attempts + 1,
                    fetch_error = %s
                WHERE id = %s
            """, (error, article_id))
    conn.commit()


def mark_synced_to_weaviate(conn, article_id: int, weaviate_uuid: uuid.UUID):
    """Mark article as synced to Weaviate"""
    with conn.cursor() as cur:
        cur.execute("""
            UPDATE website_monitoring.articles
            SET synced_to_weaviate = true,
                synced_at = now(),
                weaviate_uuid = %s
            WHERE id = %s
        """, (str(weaviate_uuid), article_id))
    conn.commit()


# ---------- Weaviate Upload ----------
def upload_to_weaviate(client: weaviate.WeaviateClient, article: Dict, 
                       fulltext: str, word_count: int, embedder: ContentEmbedder) -> uuid.UUID:
    """Upload article with fulltext to Weaviate ClSciAI_Misc"""
    
    # Generate embedding from fulltext
    logger.debug(f"Embedding article: {article['title'][:50]}...")
    embedding = embedder.embed(fulltext)
    
    # Upload using unified misc module
    obj_uuid = upload_misc_content(
        client=client,
        source='website',
        source_id=article['id'],
        title=article['title'],
        text=fulltext,
        embedding=embedding,
        chunk_index=0,  # Single chunk per article for now
        origin_url=article['url'],
        origin_name=article['website_name'],
        origin_type=article['website_type'],
        tags=[article['website_type'], 'pd_monitoring'],
        publication_date=article.get('publication_date'),
        website_priority=article.get('priority', 5),
    )
    
    logger.info(f"  ✓ Uploaded to {MISC_COLLECTION}: {article['title'][:60]}")
    return obj_uuid


# ---------- Main ----------
def main():
    parser = argparse.ArgumentParser(description="Fetch fulltext and sync to Weaviate")
    parser.add_argument('--limit', type=int, default=100,
                       help='Max articles to process')
    parser.add_argument('--batch-size', type=int, default=10,
                       help='Process batch size before commit')
    parser.add_argument('--retry-failed', action='store_true',
                       help='Retry previously failed fetches')
    args = parser.parse_args()

    logger.info("="*60)
    logger.info("Website to Weaviate Pipeline")
    logger.info(f"Target collection: {MISC_COLLECTION}")
    logger.info("="*60)

    # Initialize
    conn = psycopg.connect(PG_DSN)
    fetcher = FulltextFetcher()
    embedder = ContentEmbedder()
    client = weaviate.connect_to_local()

    try:
        # Ensure collection exists
        ensure_misc_collection(client)
        
        # Fetch articles needing processing
        articles = fetch_articles_for_processing(conn, args.limit, args.retry_failed)

        if not articles:
            logger.info("No articles to process")
            return 0

        logger.info(f"Processing {len(articles)} articles...\n")

        success_count = 0
        failed_count = 0

        for i, article in enumerate(articles, 1):
            logger.info(f"[{i}/{len(articles)}] {article['title'][:70]}")
            logger.info(f"  URL: {article['url']}")

            # Fetch fulltext
            result = fetcher.fetch_fulltext(article['url'])

            if result['success']:
                # Upload to Weaviate
                try:
                    weaviate_uuid = upload_to_weaviate(
                        client,
                        article,
                        result['fulltext'],
                        result['word_count'],
                        embedder
                    )

                    # Update PostgreSQL
                    update_article_fulltext_status(
                        conn, article['id'], True, result['word_count']
                    )
                    mark_synced_to_weaviate(conn, article['id'], weaviate_uuid)

                    logger.info(f"  ✓ Complete ({result['word_count']} words)")
                    success_count += 1

                except Exception as e:
                    logger.error(f"  ✗ Upload failed: {e}")
                    update_article_fulltext_status(
                        conn, article['id'], False, error=f"Upload error: {e}"
                    )
                    failed_count += 1

            else:
                # Fetch failed
                logger.warning(f"  ✗ Fetch failed: {result['error']}")
                update_article_fulltext_status(
                    conn, article['id'], False, error=result['error']
                )
                failed_count += 1

            # Small delay between fetches
            if i < len(articles):
                time.sleep(0.5)

        logger.info("\n" + "="*60)
        logger.info("Pipeline Complete")
        logger.info(f"Success: {success_count}")
        logger.info(f"Failed: {failed_count}")
        logger.info("="*60)

        return 0

    finally:
        conn.close()
        client.close()

if __name__ == "__main__":
    exit(main())