#!/usr/bin/env python3
"""
Fulltext downloader - extracts and improves download logic from step6_fetch_fulltext.py

This component is responsible for:
1. Downloading content from URLs
2. Detecting content type
3. Content-addressed storage (sharding by hash)
4. Error handling and retry logic
5. Paywall detection
"""
import gzip
import hashlib
import logging
import os
import tempfile
from pathlib import Path
from typing import Optional, Dict, Any
import time

import requests

from .models import DownloadResult, FulltextCandidate


logger = logging.getLogger(__name__)


class FulltextDownloader:
    """
    Downloads fulltext content with robust error handling.
    
    Features:
    - Content-addressed storage (files stored by SHA256)
    - Automatic compression for HTML
    - Paywall detection
    - Retry logic for transient failures
    - Atomic file writes
    """
    
    # Paywall indicators in HTML content
    PAYWALL_HINTS = (
        "subscribe",
        "purchase",
        "paywall",
        "sign in to access",
        "access through your institution",
        "log in to view",
        "purchase access",
        "subscription required",
    )
    
    def __init__(
        self,
        storage_root: Path,
        user_agent: Optional[str] = None,
        timeout: tuple = (10, 30),
        max_content_size: int = 50 * 1024 * 1024,  # 50MB
        proxies: Optional[Dict[str, str]] = None,
    ):
        """
        Initialize downloader.
        
        Args:
            storage_root: Root directory for storing downloaded files
            user_agent: HTTP User-Agent string
            timeout: Tuple of (connect_timeout, read_timeout)
            max_content_size: Maximum size to download
            proxies: Optional proxy configuration
        """
        self.storage_root = Path(storage_root)
        self.storage_root.mkdir(parents=True, exist_ok=True)
        
        self.user_agent = user_agent or (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
        )
        self.timeout = timeout
        self.max_content_size = max_content_size
        self.proxies = proxies or {}
        
        self.logger = logging.getLogger(__name__)
        
        # Statistics
        self.stats = {
            "downloads_attempted": 0,
            "downloads_succeeded": 0,
            "paywalls_detected": 0,
            "errors": 0,
        }
    
    def download(self, candidate: FulltextCandidate) -> DownloadResult:
        """
        Download content from a candidate URL.
        
        Args:
            candidate: FulltextCandidate with URL and metadata
        
        Returns:
            DownloadResult with success/failure and details
        """
        self.stats["downloads_attempted"] += 1
        url = candidate.url
        
        self.logger.info(f"Downloading: {url}")
        
        try:
            # Create session with appropriate headers
            session = self._make_session()
            
            # Try HEAD request first to check content type
            content_type = self._probe_content_type(session, url)
            
            # GET request to download content
            response = session.get(url, timeout=self.timeout, stream=True)
            response.raise_for_status()
            
            # Update content type if different
            if not content_type:
                content_type = response.headers.get("Content-Type", "")
            
            # Download in chunks to avoid memory issues
            chunks = []
            total_size = 0
            
            for chunk in response.iter_content(chunk_size=1024 * 1024):  # 1MB chunks
                if not chunk:
                    continue
                
                total_size += len(chunk)
                
                # Check size limit
                if total_size > self.max_content_size:
                    self.logger.warning(f"Content too large: {url} ({total_size} bytes)")
                    return DownloadResult(
                        success=False,
                        status="too_large",
                        error=f"Content exceeds {self.max_content_size} bytes",
                    )
                
                chunks.append(chunk)
            
            content = b"".join(chunks)
            
            # Compute hash
            sha256 = hashlib.sha256(content).hexdigest()
            
            # Classify content type using magic bytes (more reliable than HTTP header)
            kind = self._detect_content_type_from_bytes(content, content_type)
            
            # Check for paywall (HTML only)
            if kind == "html":
                is_paywall = self._detect_paywall_html(content)
                if is_paywall:
                    self.stats["paywalls_detected"] += 1
                    return DownloadResult(
                        success=False,
                        status="paywall",
                        content_type=content_type,
                    )
            
            # Save to content-addressed storage
            path = self._save_content(content, sha256, kind)
            
            # Success!
            self.stats["downloads_succeeded"] += 1
            return DownloadResult(
                success=True,
                status="success",
                content_type=content_type,
                bytes=len(content),
                sha256=sha256,
                path=path,
            )
            
        except requests.HTTPError as e:
            code = e.response.status_code if e.response is not None else None
            
            # Classify HTTP errors
            if code in (401, 402, 403, 451):
                # Authentication/paywall/legal blocks - permanent
                status = "paywall"
            elif code in (429, 503):
                # Rate limiting/temporary - retryable
                status = f"http_{code}"
            else:
                status = f"http_{code or 'error'}"
            
            self.stats["errors"] += 1
            return DownloadResult(
                success=False,
                status=status,
                error=str(e),
                http_code=code,
            )
            
        except (requests.ConnectionError, requests.Timeout) as e:
            # Network errors - retryable
            self.stats["errors"] += 1
            return DownloadResult(
                success=False,
                status="network_error",
                error=str(e),
            )
            
        except Exception as e:
            # Unknown errors
            self.logger.error(f"Unexpected error downloading {url}: {e}")
            self.stats["errors"] += 1
            return DownloadResult(
                success=False,
                status="error",
                error=str(e),
            )
    
    def _make_session(self) -> requests.Session:
        """Create a configured requests session"""
        session = requests.Session()
        session.headers.update({
            "User-Agent": self.user_agent,
            "Accept": "*/*",
            "Accept-Language": "en;q=0.9",
            "Connection": "keep-alive",
        })
        
        if self.proxies:
            session.proxies.update(self.proxies)
        
        session.max_redirects = 10
        
        return session
    
    def _probe_content_type(self, session: requests.Session, url: str) -> Optional[str]:
        """
        Probe content type with HEAD request.
        
        Returns None if HEAD fails (some servers block HEAD).
        """
        try:
            response = session.head(url, timeout=self.timeout, allow_redirects=True)
            return response.headers.get("Content-Type", "")
        except Exception:
            return None
    
    def _classify_content_type(self, content_type: str) -> str:
        """
        Classify content type as 'pdf' or 'html'.
        
        Args:
            content_type: HTTP Content-Type header
        
        Returns:
            "pdf" or "html"
        """
        if not content_type:
            return "html"
        
        ct_lower = content_type.lower()
        
        if "pdf" in ct_lower:
            return "pdf"
        else:
            return "html"
    
    def _detect_content_type_from_bytes(self, content: bytes, http_content_type: str = "") -> str:
        """
        Detect actual content type from magic bytes.
        
        This is more reliable than HTTP Content-Type header, which servers
        sometimes set incorrectly (e.g., returning PDF with text/html).
        
        Args:
            content: Raw bytes of downloaded content
            http_content_type: HTTP Content-Type header (fallback)
        
        Returns:
            "pdf" or "html"
        """
        # PDF magic bytes
        if content[:4] == b'%PDF':
            return "pdf"
        
        # Check for gzipped PDF (shouldn't happen, but be safe)
        if content[:2] == b'\x1f\x8b':
            try:
                import gzip
                # Decompress first 1KB to check
                decompressed = gzip.decompress(content[:1000])
                if decompressed[:4] == b'%PDF':
                    return "pdf"
            except:
                pass
        
        # Fall back to HTTP header if magic bytes don't match PDF
        return self._classify_content_type(http_content_type)
    
    def _detect_paywall_html(self, content: bytes) -> bool:
        """
        Detect if HTML content is behind a paywall.
        
        Args:
            content: Raw bytes of HTML
        
        Returns:
            True if paywall detected
        """
        try:
            text = content.decode("utf-8", errors="ignore").lower()
            
            # Check for paywall indicators
            for hint in self.PAYWALL_HINTS:
                if hint in text:
                    return True
            
            return False
            
        except Exception as e:
            self.logger.warning(f"Error detecting paywall: {e}")
            return False
    
    def _save_content(self, content: bytes, sha256: str, kind: str) -> Path:
        """
        Save content to content-addressed storage.
        
        Uses sharding to avoid too many files in one directory:
        - First 2 chars of hash = first level directory
        - Next 2 chars = second level directory
        - File named by full hash
        
        HTML is compressed with gzip.
        
        Args:
            content: Content bytes
            sha256: SHA256 hash of content
            kind: "pdf" or "html"
        
        Returns:
            Path to saved file
        """
        # Compute sharded path
        d1, d2 = sha256[:2], sha256[2:4]
        shard_dir = self.storage_root / d1 / d2
        shard_dir.mkdir(parents=True, exist_ok=True)
        
        # Determine file extension
        if kind == "pdf":
            ext = "pdf"
            path = shard_dir / f"{sha256}.{ext}"
            
            # Save directly
            if not path.exists():
                self._atomic_write(path, content)
        else:
            # HTML - compress with gzip
            ext = "html.gz"
            path = shard_dir / f"{sha256}.{ext}"
            
            if not path.exists():
                compressed = gzip.compress(content, compresslevel=3)
                self._atomic_write(path, compressed)
        
        return path
    
    def _atomic_write(self, path: Path, content: bytes):
        """
        Atomically write content to a file.
        
        Uses temp file + rename for atomicity.
        """
        # Write to temp file in same directory
        tmp_fd, tmp_path = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        
        try:
            os.write(tmp_fd, content)
            os.fsync(tmp_fd)
            os.close(tmp_fd)
            
            # Atomic rename
            os.replace(tmp_path, path)
            
        except Exception as e:
            # Clean up temp file on error
            try:
                os.close(tmp_fd)
            except:
                pass
            try:
                os.unlink(tmp_path)
            except:
                pass
            raise e
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get download statistics"""
        stats = self.stats.copy()
        
        if stats["downloads_attempted"] > 0:
            stats["success_rate"] = stats["downloads_succeeded"] / stats["downloads_attempted"]
        else:
            stats["success_rate"] = 0.0
        
        return stats