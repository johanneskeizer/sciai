#!/usr/bin/env python3
"""
scrape_websites.py - Website scraper for article discovery

This script scrapes configured websites to discover new articles.
It stores ONLY metadata in PostgreSQL (title, URL, date).
Fulltext content is fetched later by website_to_weaviate.py.

Usage:
    python scrape_websites.py [--config CONFIG_FILE] [--limit N]
"""
from _infra.config import load_settings
import os
import re
import json
import logging
import hashlib
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any, Optional
import requests
from bs4 import BeautifulSoup
import psycopg
from psycopg.rows import dict_row
from dotenv import load_dotenv, find_dotenv
from urllib.parse import urljoin, urlparse
import time
import argparse
import urllib3

# Disable SSL warnings
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

settings = load_settings()

# ---------- Configuration ----------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("WebsiteScraper")

# ---------- Environment Setup ----------
def load_env():
    """Load environment variables"""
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

# ---------- Database Functions ----------
def init_schema(conn):
    """Initialize database schema"""
    schema_file = Path(__file__).parent / "schema.sql"
    if schema_file.exists():
        with open(schema_file) as f:
            conn.execute(f.read())
        logger.info("Database schema initialized")
    else:
        logger.warning(f"Schema file not found: {schema_file}")

def sync_websites_to_db(conn, config: dict) -> int:
    """Sync websites from config to database"""
    synced = 0
    for website in config.get('websites', []):
        with conn.cursor() as cur:
            # Upsert website
            cur.execute("""
                INSERT INTO website_monitoring.websites
                (name, url, type, priority, enabled, verify_ssl, selectors)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (url) DO UPDATE SET
                    name = EXCLUDED.name,
                    type = EXCLUDED.type,
                    priority = EXCLUDED.priority,
                    enabled = EXCLUDED.enabled,
                    verify_ssl = EXCLUDED.verify_ssl,
                    selectors = EXCLUDED.selectors,
                    updated_at = now()
                RETURNING id
            """, (
                website['name'],
                website['url'],
                website['type'],
                website.get('priority', 5),
                website.get('enabled', True),
                website.get('verify_ssl', True),
                json.dumps(website.get('selectors', {}))
            ))
            synced += 1
    conn.commit()
    logger.info(f"Synced {synced} websites to database")
    return synced

def load_enabled_websites(conn) -> List[Dict]:
    """Load enabled websites from database"""
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("""
            SELECT id, name, url, type, priority, verify_ssl, selectors
            FROM website_monitoring.websites
            WHERE enabled = true
            ORDER BY priority DESC, name
        """)
        websites = cur.fetchall()
        # Parse selectors JSON
        for w in websites:
            if isinstance(w['selectors'], str):
                w['selectors'] = json.loads(w['selectors'])
        return websites

def generate_content_hash(url: str) -> str:
    """Generate SHA256 hash of URL for deduplication"""
    return hashlib.sha256(url.encode('utf-8')).hexdigest()

def store_article(conn, website_id: int, title: str, url: str, publication_date: Optional[str]) -> bool:
    """
    Store article metadata in database.
    Returns True if new article, False if duplicate.
    """
    content_hash = generate_content_hash(url)

    with conn.cursor() as cur:
        cur.execute("""
            INSERT INTO website_monitoring.articles
            (website_id, title, url, content_hash, publication_date)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (content_hash) DO NOTHING
            RETURNING id
        """, (website_id, title, url, content_hash, publication_date))

        result = cur.fetchone()
        return result is not None  # True if inserted, False if duplicate

def log_scrape(conn, website_id: int, articles_found: int, articles_new: int,
               duration: float, success: bool, error: Optional[str] = None):
    """Log scraping activity"""
    with conn.cursor() as cur:
        cur.execute("""
            INSERT INTO website_monitoring.scrape_log
            (website_id, articles_found, articles_new, duration_seconds, success, error_message)
            VALUES (%s, %s, %s, %s, %s, %s)
        """, (website_id, articles_found, articles_new, duration, success, error))

        # Update website last_scraped_at
        cur.execute("""
            UPDATE website_monitoring.websites
            SET last_scraped_at = now(),
                scrape_count = scrape_count + 1
            WHERE id = %s
        """, (website_id,))
    conn.commit()

# ---------- Web Scraper ----------
class WebsiteScraper:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        })

    def scrape_website(self, website: Dict) -> List[Dict[str, Any]]:
        """
        Scrape a website and extract article metadata.
        Returns list of articles with: {title, url, publication_date}
        """
        try:
            # Check if RSS feed
            if website['url'].endswith('.xml') or '/rss' in website['url']:
                return self._scrape_rss(website)
            else:
                return self._scrape_html(website)
        except Exception as e:
            logger.error(f"Failed to scrape {website['name']}: {e}")
            return []

    def _scrape_rss(self, website: Dict) -> List[Dict]:
        """Scrape RSS/Atom feed"""
        try:
            response = self.session.get(
                website['url'],
                timeout=30,
                verify=website['verify_ssl']
            )
            response.raise_for_status()

            soup = BeautifulSoup(response.content, 'xml')
            items = soup.find_all('item') or soup.find_all('entry')

            articles = []
            for item in items:
                try:
                    title_elem = item.find('title')
                    title = title_elem.get_text().strip() if title_elem else None

                    link_elem = item.find('link')
                    if link_elem:
                        link = link_elem.get_text().strip() if link_elem.string else link_elem.get('href', '')
                    else:
                        link = None

                    # Try multiple date fields
                    date_elem = item.find('pubDate') or item.find('published') or item.find('updated')
                    date_text = date_elem.get_text().strip() if date_elem else None
                    publication_date = self._parse_date(date_text)

                    if title and link:
                        articles.append({
                            'title': title[:500],  # Limit title length
                            'url': link,
                            'publication_date': publication_date
                        })
                except Exception as e:
                    logger.debug(f"Failed to parse RSS item: {e}")
                    continue

            logger.info(f"RSS: Found {len(articles)} articles from {website['name']}")
            return articles

        except Exception as e:
            logger.error(f"RSS scraping failed for {website['name']}: {e}")
            return []

    def _scrape_html(self, website: Dict) -> List[Dict]:
        """Scrape HTML website using CSS selectors"""
        try:
            response = self.session.get(
                website['url'],
                timeout=30,
                verify=website['verify_ssl']
            )
            response.raise_for_status()

            soup = BeautifulSoup(response.content, 'html.parser')
            selectors = website['selectors']

            # Find article containers
            articles = []
            article_elements = soup.select(selectors.get('articles', 'article'))

            for elem in article_elements[:50]:  # Limit to 50 per website
                try:
                    # Extract title
                    title_elem = elem.select_one(selectors.get('title', 'h2, h3'))
                    title = title_elem.get_text().strip() if title_elem else None

                    # Extract link
                    link_elem = elem.select_one(selectors.get('link', 'a'))
                    if link_elem:
                        href = link_elem.get('href', '')
                        link = urljoin(website['url'], href) if href else None
                    else:
                        link = None

                    # Extract date
                    date_elem = elem.select_one(selectors.get('date', 'time, .date'))
                    date_text = None
                    if date_elem:
                        date_text = date_elem.get('datetime') or date_elem.get_text().strip()
                    publication_date = self._parse_date(date_text)

                    if title and link and len(link) > 10:
                        articles.append({
                            'title': title[:500],
                            'url': link,
                            'publication_date': publication_date
                        })
                except Exception as e:
                    logger.debug(f"Failed to parse HTML article element: {e}")
                    continue

            logger.info(f"HTML: Found {len(articles)} articles from {website['name']}")
            return articles

        except Exception as e:
            logger.error(f"HTML scraping failed for {website['name']}: {e}")
            return []

    def _parse_date(self, date_str: Optional[str]) -> Optional[str]:
        """Parse date string to YYYY-MM-DD format"""
        if not date_str:
            return None

        try:
            # Try common formats
            for fmt in [
                '%Y-%m-%d',
                '%Y-%m-%dT%H:%M:%S',
                '%Y-%m-%dT%H:%M:%SZ',
                '%a, %d %b %Y %H:%M:%S %Z',
                '%a, %d %b %Y %H:%M:%S %z',
                '%d %b %Y',
                '%B %d, %Y',
            ]:
                try:
                    dt = datetime.strptime(date_str.strip()[:25], fmt)
                    return dt.strftime('%Y-%m-%d')
                except:
                    continue

            # Extract YYYY-MM-DD pattern
            match = re.search(r'(\d{4}-\d{2}-\d{2})', date_str)
            if match:
                return match.group(1)

        except Exception as e:
            logger.debug(f"Date parsing failed for '{date_str}': {e}")

        return None

# ---------- Main ----------
def main():
    parser = argparse.ArgumentParser(description="Scrape configured websites for articles")
    parser.add_argument('--config', default='pd_websites_config.json',
                       help='Website configuration JSON file')
    parser.add_argument('--limit', type=int, help='Limit number of websites to scrape')
    args = parser.parse_args()

    # Load configuration
    config_path = Path(__file__).parent / args.config
    if not config_path.exists():
        logger.error(f"Config file not found: {config_path}")
        return 1

    with open(config_path) as f:
        config = json.load(f)

    logger.info(f"Loaded configuration with {len(config.get('websites', []))} websites")

    # Connect to database
    conn = psycopg.connect(PG_DSN)

    try:
        # Initialize schema
        init_schema(conn)

        # Sync websites to database
        sync_websites_to_db(conn, config)

        # Load enabled websites
        websites = load_enabled_websites(conn)

        if args.limit:
            websites = websites[:args.limit]

        logger.info(f"Scraping {len(websites)} enabled websites...")

        # Scrape each website
        scraper = WebsiteScraper()
        total_found = 0
        total_new = 0

        for website in websites:
            logger.info(f"Scraping: {website['name']} ({website['url']})")
            start_time = time.time()

            try:
                articles = scraper.scrape_website(website)
                articles_found = len(articles)
                articles_new = 0

                # Store articles
                for article in articles:
                    if store_article(conn, website['id'], article['title'],
                                   article['url'], article['publication_date']):
                        articles_new += 1

                conn.commit()

                duration = time.time() - start_time
                log_scrape(conn, website['id'], articles_found, articles_new, duration, True)

                logger.info(f"  ✓ Found {articles_found}, New {articles_new} ({duration:.1f}s)")

                total_found += articles_found
                total_new += articles_new

                # Be polite, delay between requests
                time.sleep(config.get('settings', {}).get('scrape_delay', 1.0))

            except Exception as e:
                duration = time.time() - start_time
                log_scrape(conn, website['id'], 0, 0, duration, False, str(e))
                logger.error(f"  ✗ Error: {e}")

        logger.info(f"\n{'='*60}")
        logger.info(f"Scraping complete!")
        logger.info(f"Total articles found: {total_found}")
        logger.info(f"New articles: {total_new}")
        logger.info(f"{'='*60}\n")

        return 0

    finally:
        conn.close()

if __name__ == "__main__":
    exit(main())
