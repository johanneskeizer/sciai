#!/usr/bin/env python3
"""
Landing Page Extractor - extracts fulltext URLs from publisher landing pages.

Most scholarly landing pages contain machine-readable links to the actual PDF
following the Highwire Press / Google Scholar conventions.

This component is used by the coordinator when a download is classified as
a landing page, and also retroactively on existing landing page files.
"""
import gzip
import logging
import re
from pathlib import Path
from typing import List, Optional
from urllib.parse import urljoin

from .models import FulltextCandidate

logger = logging.getLogger(__name__)

try:
    from bs4 import BeautifulSoup
    HAS_BS4 = True
except ImportError:
    HAS_BS4 = False
    logger.warning(
        "beautifulsoup4 not installed; landing page extraction will use regex fallback. "
        "Install with: pip install beautifulsoup4"
    )


class LandingPageExtractor:
    """
    Extracts fulltext URLs from publisher landing pages.

    Extraction methods (in priority order):
    1. Meta tags (citation_pdf_url, etc.) - Highwire/Scholar convention
    2. Link tags (<link rel="alternate" type="application/pdf">)
    3. Anchor tags with PDF-like hrefs
    """

    # Meta tags containing PDF URLs (priority order)
    META_PDF_TAGS = [
        {"name": "citation_pdf_url"},
        {"name": "citation_full_html_url"},
        {"name": "citation_xml_url"},
        {"name": "fulltext_pdf"},
        {"property": "citation_pdf_url"},
    ]

    # URL patterns that suggest a PDF link
    PDF_URL_PATTERNS = [
        re.compile(r"/pdf/", re.IGNORECASE),
        re.compile(r"\.pdf(\?|$)", re.IGNORECASE),
        re.compile(r"/pdfdirect/", re.IGNORECASE),
        re.compile(r"/reader/", re.IGNORECASE),
        # Elsevier-specific
        re.compile(r"/pdfft\?", re.IGNORECASE),
        re.compile(r"/science/article/pii/[^/]+/pdf", re.IGNORECASE),
    ]

    def extract(
        self,
        html_content: str,
        base_url: str,
        paper_id: int = 0,
    ) -> List[FulltextCandidate]:
        """
        Extract fulltext URLs from landing page HTML.

        Args:
            html_content: Raw HTML string
            base_url: URL of the landing page (for resolving relative URLs)
            paper_id: Paper ID for candidate construction

        Returns:
            List of FulltextCandidate objects, ordered by confidence
        """
        candidates = []
        seen_urls = set()

        if HAS_BS4:
            candidates.extend(
                self._extract_with_bs4(html_content, base_url, paper_id, seen_urls)
            )
        else:
            candidates.extend(
                self._extract_with_regex(html_content, base_url, paper_id, seen_urls)
            )

        return candidates

    def _extract_with_bs4(
        self,
        html: str,
        base_url: str,
        paper_id: int,
        seen_urls: set,
    ) -> List[FulltextCandidate]:
        """Extract URLs using BeautifulSoup."""
        candidates = []
        soup = BeautifulSoup(html, "html.parser")

        # 1. Meta tags (highest confidence)
        for attrs in self.META_PDF_TAGS:
            tag = soup.find("meta", attrs=attrs)
            if tag and tag.get("content"):
                url = urljoin(base_url, tag["content"].strip())
                if url not in seen_urls:
                    seen_urls.add(url)
                    source_label = list(attrs.values())[0]
                    candidates.append(FulltextCandidate(
                        paper_id=paper_id,
                        url=url,
                        source=f"extracted_meta_{source_label}",
                        priority=9,
                        confidence=0.90,
                        metadata={"extraction_method": "meta_tag", "tag": source_label},
                    ))

        # 2. Link tags with type="application/pdf"
        for link in soup.find_all("link", rel="alternate"):
            if link.get("type", "").lower() == "application/pdf" and link.get("href"):
                url = urljoin(base_url, link["href"].strip())
                if url not in seen_urls:
                    seen_urls.add(url)
                    candidates.append(FulltextCandidate(
                        paper_id=paper_id,
                        url=url,
                        source="extracted_link_alternate",
                        priority=8,
                        confidence=0.85,
                        metadata={"extraction_method": "link_tag"},
                    ))

        # 3. Anchor tags with PDF-like hrefs (context-aware scoring)
        FULLTEXT_LINK_TEXTS = {"full text", "article pdf", "download pdf", "pdf",
                               "download article", "full article", "read full"}

        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            if any(p.search(href) for p in self.PDF_URL_PATTERNS):
                url = urljoin(base_url, href)
                if url not in seen_urls:
                    seen_urls.add(url)

                    # Check link text for fulltext indicators
                    link_text = a.get_text(strip=True).lower()
                    parent_text = ""
                    if a.parent:
                        parent_text = a.parent.get_text(strip=True).lower()

                    is_fulltext_link = any(ft in link_text or ft in parent_text
                                           for ft in FULLTEXT_LINK_TEXTS)

                    candidates.append(FulltextCandidate(
                        paper_id=paper_id,
                        url=url,
                        source="extracted_anchor_pdf",
                        priority=7 if is_fulltext_link else 5,
                        confidence=0.75 if is_fulltext_link else 0.45,
                        metadata={
                            "extraction_method": "anchor_tag",
                            "link_text": link_text[:100],
                            "fulltext_link": is_fulltext_link,
                        },
                    ))

        return candidates

    def _extract_with_regex(
        self,
        html: str,
        base_url: str,
        paper_id: int,
        seen_urls: set,
    ) -> List[FulltextCandidate]:
        """Regex fallback when BeautifulSoup is not available."""
        candidates = []

        # Meta tag extraction via regex
        meta_pattern = re.compile(
            r'<meta\s+[^>]*name=["\']citation_pdf_url["\'][^>]*content=["\']([^"\']+)["\']',
            re.IGNORECASE,
        )
        for match in meta_pattern.finditer(html):
            url = urljoin(base_url, match.group(1).strip())
            if url not in seen_urls:
                seen_urls.add(url)
                candidates.append(FulltextCandidate(
                    paper_id=paper_id,
                    url=url,
                    source="extracted_meta_citation_pdf_url",
                    priority=9,
                    confidence=0.90,
                    metadata={"extraction_method": "regex_meta"},
                ))

        # Also try content-before-name ordering
        meta_pattern2 = re.compile(
            r'<meta\s+[^>]*content=["\']([^"\']+)["\'][^>]*name=["\']citation_pdf_url["\']',
            re.IGNORECASE,
        )
        for match in meta_pattern2.finditer(html):
            url = urljoin(base_url, match.group(1).strip())
            if url not in seen_urls:
                seen_urls.add(url)
                candidates.append(FulltextCandidate(
                    paper_id=paper_id,
                    url=url,
                    source="extracted_meta_citation_pdf_url",
                    priority=9,
                    confidence=0.90,
                    metadata={"extraction_method": "regex_meta"},
                ))

        # Also check citation_full_html_url, citation_xml_url, fulltext_pdf
        for tag_name in ["citation_full_html_url", "citation_xml_url", "fulltext_pdf"]:
            pattern_a = re.compile(
                rf'<meta\s+[^>]*name=["\']{ tag_name }["\'][^>]*content=["\']([^"\']+)["\']',
                re.IGNORECASE,
            )
            pattern_b = re.compile(
                rf'<meta\s+[^>]*content=["\']([^"\']+)["\'][^>]*name=["\']{ tag_name }["\']',
                re.IGNORECASE,
            )
            for pattern in [pattern_a, pattern_b]:
                for match in pattern.finditer(html):
                    url = urljoin(base_url, match.group(1).strip())
                    if url not in seen_urls:
                        seen_urls.add(url)
                        candidates.append(FulltextCandidate(
                            paper_id=paper_id,
                            url=url,
                            source=f"extracted_meta_{tag_name}",
                            priority=9 if "pdf" in tag_name else 8,
                            confidence=0.85,
                            metadata={"extraction_method": "regex_meta", "tag": tag_name},
                        ))

        # Anchor tags with PDF patterns
        anchor_pattern = re.compile(r'href=["\']([^"\']*\.pdf[^"\']*)["\']', re.IGNORECASE)
        for match in anchor_pattern.finditer(html):
            url = urljoin(base_url, match.group(1).strip())
            if url not in seen_urls:
                seen_urls.add(url)
                candidates.append(FulltextCandidate(
                    paper_id=paper_id,
                    url=url,
                    source="extracted_anchor_pdf",
                    priority=6,
                    confidence=0.55,
                    metadata={"extraction_method": "regex_anchor"},
                ))

        return candidates

    @staticmethod
    def read_html_file(path: Path) -> Optional[str]:
        """Read an HTML file from disk, decompressing if gzipped."""
        try:
            if path.suffix == ".gz":
                with gzip.open(path, "rb") as f:
                    return f.read().decode("utf-8", errors="ignore")
            else:
                with open(path, "rb") as f:
                    return f.read().decode("utf-8", errors="ignore")
        except Exception as e:
            logger.warning(f"Could not read {path}: {e}")
            return None
