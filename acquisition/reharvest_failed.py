#!/usr/bin/env python3
"""
reharvest_failed.py - Re-download corrupted fulltext files

This script re-downloads files that failed during the original harvest.
It queries docs.files WHERE status = 'error_read' and re-fetches from origin_url.

Key improvements over original downloader:
1. Uses magic bytes to detect PDF vs HTML (not HTTP Content-Type)
2. Doesn't gzip PDFs disguised as HTML
3. Updates docs.files directly

Usage:
    python reharvest_failed.py [--limit N] [--dry-run]
"""

import argparse
import gzip
import hashlib
import logging
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional, Tuple

import psycopg
from psycopg.rows import dict_row
import requests
from dotenv import load_dotenv, find_dotenv

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("ReharvestFailed")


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


# PDF magic bytes
PDF_MAGIC = b'%PDF'


def detect_content_type(content: bytes) -> str:
    """
    Detect actual content type from magic bytes.
    
    Returns 'pdf' or 'html'.
    """
    if content[:4] == PDF_MAGIC:
        return 'pdf'
    
    # Check for gzipped content
    if content[:2] == b'\x1f\x8b':
        try:
            decompressed = gzip.decompress(content[:1000])
            if decompressed[:4] == PDF_MAGIC:
                return 'pdf'
        except:
            pass
    
    return 'html'


def download_url(url: str, timeout: int = 30) -> Tuple[Optional[bytes], Optional[str]]:
    """
    Download content from URL.
    
    Returns (content, error) tuple.
    """
    headers = {
        'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124.0 Safari/537.36',
        'Accept': '*/*',
    }
    
    try:
        response = requests.get(url, headers=headers, timeout=timeout, allow_redirects=True)
        response.raise_for_status()
        return response.content, None
        
    except requests.HTTPError as e:
        code = e.response.status_code if e.response else None
        return None, f"HTTP {code}"
        
    except requests.Timeout:
        return None, "timeout"
        
    except requests.ConnectionError as e:
        return None, f"connection_error: {e}"
        
    except Exception as e:
        return None, str(e)


def save_content(content: bytes, storage_root: Path, content_type: str) -> Tuple[str, Path]:
    """
    Save content to content-addressed storage.
    
    Returns (sha256, path) tuple.
    """
    sha256 = hashlib.sha256(content).hexdigest()
    
    # Sharded path
    d1, d2 = sha256[:2], sha256[2:4]
    shard_dir = storage_root / d1 / d2
    shard_dir.mkdir(parents=True, exist_ok=True)
    
    if content_type == 'pdf':
        path = shard_dir / f"{sha256}.pdf"
        if not path.exists():
            atomic_write(path, content)
    else:
        # HTML - compress with gzip
        path = shard_dir / f"{sha256}.html.gz"
        if not path.exists():
            compressed = gzip.compress(content, compresslevel=3)
            atomic_write(path, compressed)
    
    return sha256, path


def atomic_write(path: Path, content: bytes):
    """Atomically write content to file."""
    tmp_fd, tmp_path = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        os.write(tmp_fd, content)
        os.fsync(tmp_fd)
        os.close(tmp_fd)
        os.replace(tmp_path, path)
    except Exception as e:
        try:
            os.close(tmp_fd)
        except:
            pass
        try:
            os.unlink(tmp_path)
        except:
            pass
        raise e


def get_failed_files(conn, limit: int):
    """Get files with error_read status."""
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("""
            SELECT file_id, paper_id, origin_url, path, storage_path
            FROM docs.files
            WHERE status = 'error_read'
              AND origin_url IS NOT NULL
            ORDER BY file_id
            LIMIT %s
        """, (limit,))
        return cur.fetchall()


def update_file_success(conn, file_id: int, sha256: str, path: Path, 
                        content_type: str, size: int):
    """Update file record after successful re-download."""
    with conn.cursor() as cur:
        # Determine mime type
        if content_type == 'pdf':
            mime = 'application/pdf'
            ext = '.pdf'
        else:
            mime = 'text/html'
            ext = '.html'
        
        cur.execute("""
            UPDATE docs.files
            SET sha256 = %s,
                path = %s,
                storage_path = %s,
                mime = %s,
                ext = %s,
                bytes = %s,
                status = NULL,
                content_type = %s
            WHERE file_id = %s
        """, (sha256, str(path), str(path), mime, ext, size, 
              'fulltext_pdf' if content_type == 'pdf' else 'fulltext_html',
              file_id))
    conn.commit()


def update_file_failed(conn, file_id: int, error: str):
    """Update file record after failed re-download."""
    with conn.cursor() as cur:
        # Keep error_read status but could add error details
        cur.execute("""
            UPDATE docs.files
            SET status = 'error_read'
            WHERE file_id = %s
        """, (file_id,))
    conn.commit()


def main():
    parser = argparse.ArgumentParser(description="Re-harvest failed fulltext downloads")
    parser.add_argument('--limit', type=int, default=100, help='Max files to process')
    parser.add_argument('--dry-run', action='store_true', help='Show what would be done')
    parser.add_argument('--storage', type=str, default='/ai/data/harvest/fulltext',
                       help='Storage root directory')
    parser.add_argument('--delay', type=float, default=0.5, help='Delay between requests')
    args = parser.parse_args()

    dsn = load_env()
    storage_root = Path(args.storage)
    
    logger.info("=" * 60)
    logger.info("Re-harvest Failed Fulltext Downloads")
    logger.info("=" * 60)
    
    conn = psycopg.connect(dsn)
    
    try:
        # Get failed files
        files = get_failed_files(conn, args.limit)
        logger.info(f"Found {len(files)} files to re-harvest")
        
        if args.dry_run:
            logger.info("[DRY RUN] Would process:")
            for f in files[:10]:
                logger.info(f"  {f['file_id']}: {f['origin_url'][:80]}")
            if len(files) > 10:
                logger.info(f"  ... and {len(files) - 10} more")
            return 0
        
        # Process files
        success_count = 0
        fail_count = 0
        
        for i, file in enumerate(files, 1):
            file_id = file['file_id']
            url = file['origin_url']
            
            logger.info(f"[{i}/{len(files)}] file_id={file_id}")
            logger.info(f"  URL: {url[:80]}...")
            
            # Download
            content, error = download_url(url)
            
            if error:
                logger.warning(f"  ✗ Download failed: {error}")
                update_file_failed(conn, file_id, error)
                fail_count += 1
                time.sleep(args.delay)
                continue
            
            # Detect actual content type from magic bytes
            content_type = detect_content_type(content)
            logger.info(f"  Content type: {content_type} ({len(content)} bytes)")
            
            # Check if it's actually valid
            if content_type == 'pdf' and content[:4] != PDF_MAGIC:
                logger.warning(f"  ✗ Invalid PDF content")
                update_file_failed(conn, file_id, "invalid_pdf")
                fail_count += 1
                time.sleep(args.delay)
                continue
            
            # Save to storage
            sha256, path = save_content(content, storage_root, content_type)
            logger.info(f"  Saved: {path}")
            
            # Update database
            update_file_success(conn, file_id, sha256, path, content_type, len(content))
            logger.info(f"  ✓ Success")
            success_count += 1
            
            # Rate limiting
            time.sleep(args.delay)
        
        logger.info("")
        logger.info("=" * 60)
        logger.info("Re-harvest Complete")
        logger.info(f"  Success: {success_count}")
        logger.info(f"  Failed:  {fail_count}")
        logger.info("=" * 60)
        
        return 0
        
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())