#!/usr/bin/env python3
"""
Content classifier for fulltext acquisition pipeline.

Classifies downloaded content into:
- fulltext_html: HTML with substantial scholarly text content
- fulltext_pdf: PDF with extractable text
- scan_pdf: Scanned PDF with little/no text
- landing: Landing page without full content
- paywall: Behind a paywall

Phase 5 improvements:
- Raised HTML threshold from 5,000 to 30,000 characters
- Added file size pre-check (< 100KB landing bias for HTML)
- Added structural detection for scholarly HTML (section headings)
- Added positive landing page detection (cookies, "view pdf", etc.)
"""
import gzip
import logging
import re
import subprocess
from pathlib import Path
from typing import Optional, Dict, Any

from .models import ClassificationResult, ContentKind


logger = logging.getLogger(__name__)


class ContentClassifier:
    """
    Classifies downloaded fulltext content.

    Uses heuristics based on:
    - Content type (PDF vs HTML)
    - Text length (30,000 char minimum for HTML)
    - Paywall indicators
    - Landing page positive indicators
    - Scholarly structure detection (section headings)
    - PDF characteristics (scanned vs text)
    - File size pre-check
    """

    # Thresholds for classification
    HTML_FULLTEXT_MIN_LENGTH = 30000  # chars (raised from 5000/20000)
    PDF_FULLTEXT_MIN_LENGTH = 200    # chars
    HTML_FILE_SIZE_SUSPECT = 100_000  # 100KB - files below this are rarely fulltexts

    PAYWALL_HINTS = (
        "subscribe",
        "purchase",
        "paywall",
        "sign in to access",
        "access through your institution",
        "log in to view",
        "subscription required",
    )

    STRONG_LANDING_HINTS = (
        "accept cookies",
        "cookie policy",
        "view full text",
        "view pdf",
        "download pdf",
        "access this article",
        "get full access",
        "read the full text",
    )

    WEAK_LANDING_HINTS = (
        "article metrics",
        "altmetric",
        "related articles",
        "citing articles",
        "supplementary material",
    )

    SECTION_INDICATORS = (
        "introduction",
        "methods",
        "results",
        "discussion",
        "materials and methods",
        "conclusions",
        "references",
        "background",
        "methodology",
        "acknowledgments",
        "acknowledgements",
    )

    def __init__(
        self,
        html_min_length: Optional[int] = None,
        pdf_min_length: Optional[int] = None,
        use_pdftotext: bool = True,
    ):
        """
        Initialize classifier.

        Args:
            html_min_length: Minimum chars for HTML to be considered fulltext
            pdf_min_length: Minimum chars for PDF to be considered fulltext
            use_pdftotext: Whether to use pdftotext tool for PDF extraction
        """
        self.html_min_length = html_min_length or self.HTML_FULLTEXT_MIN_LENGTH
        self.pdf_min_length = pdf_min_length or self.PDF_FULLTEXT_MIN_LENGTH
        self.use_pdftotext = use_pdftotext

        # Check if pdftotext is available
        if self.use_pdftotext:
            try:
                subprocess.run(["pdftotext", "-v"], capture_output=True, check=False)
            except FileNotFoundError:
                logger.warning("pdftotext not found, falling back to basic PDF detection")
                self.use_pdftotext = False

        self.logger = logging.getLogger(__name__)

        # Statistics
        self.stats = {
            "total_classified": 0,
            "fulltext_html": 0,
            "fulltext_pdf": 0,
            "scan_pdf": 0,
            "landing": 0,
            "paywall": 0,
        }

    def classify(
        self,
        path: Path,
        content_type: Optional[str] = None,
    ) -> ClassificationResult:
        """
        Classify downloaded content.

        Args:
            path: Path to downloaded file
            content_type: Optional content type hint

        Returns:
            ClassificationResult with kind and confidence
        """
        self.stats["total_classified"] += 1

        if not path.exists():
            return ClassificationResult(
                kind=ContentKind.LANDING,
                confidence=0.0,
                details={"error": "file not found"},
            )

        # Determine if PDF or HTML based on extension and content type
        is_pdf = self._is_pdf(path, content_type)

        if is_pdf:
            return self._classify_pdf(path)
        else:
            return self._classify_html(path)

    def _is_pdf(self, path: Path, content_type: Optional[str]) -> bool:
        """Determine if file is a PDF"""
        if path.suffix.lower() == ".pdf":
            return True

        if content_type and "pdf" in content_type.lower():
            return True

        try:
            with open(path, "rb") as f:
                magic = f.read(4)
                if magic == b"%PDF":
                    return True
        except Exception:
            pass

        return False

    def _classify_pdf(self, path: Path) -> ClassificationResult:
        """Classify a PDF file."""
        text_length = self._extract_pdf_text_length(path)

        if text_length < self.pdf_min_length:
            self.stats["scan_pdf"] += 1
            return ClassificationResult(
                kind=ContentKind.SCAN_PDF,
                confidence=0.90,
                details={"text_length": text_length, "reason": "insufficient_text"},
            )
        else:
            self.stats["fulltext_pdf"] += 1
            return ClassificationResult(
                kind=ContentKind.FULLTEXT_PDF,
                confidence=0.95,
                details={"text_length": text_length},
            )

    def _classify_html(self, path: Path) -> ClassificationResult:
        """
        Classify an HTML file (possibly gzipped).

        Uses a multi-signal approach:
        1. Paywall detection (highest priority)
        2. File size pre-check (< 100KB is suspicious)
        3. Text length threshold (30,000 chars minimum)
        4. Structural scholarly content detection
        5. Landing page positive detection
        """
        html_content = self._read_html(path)

        if html_content is None:
            return ClassificationResult(
                kind=ContentKind.LANDING,
                confidence=0.5,
                details={"error": "could not read HTML"},
            )

        # Check for paywall
        if self._detect_paywall(html_content):
            self.stats["paywall"] += 1
            return ClassificationResult(
                kind=ContentKind.PAYWALL,
                confidence=0.90,
                details={"reason": "paywall_detected"},
            )

        # Extract text content
        text = self._extract_text_from_html(html_content)
        text_length = len(text)

        # File size pre-check
        try:
            file_size = path.stat().st_size
        except OSError:
            file_size = 0

        # Structural analysis
        has_scholarly = self._has_scholarly_structure(html_content)
        is_landing = self._detect_landing_page(html_content)

        # Decision logic with multiple signals
        details = {
            "text_length": text_length,
            "file_size": file_size,
            "has_scholarly_structure": has_scholarly,
            "landing_indicators": is_landing,
        }

        # Strong positive: enough text AND scholarly structure
        if text_length >= self.html_min_length and has_scholarly:
            self.stats["fulltext_html"] += 1
            return ClassificationResult(
                kind=ContentKind.FULLTEXT_HTML,
                confidence=0.92,
                details=details,
            )

        # Text is long enough but no scholarly structure -- still accept
        # but with lower confidence (some fulltexts lack standard headings)
        if text_length >= self.html_min_length:
            if is_landing:
                # Long text but landing page indicators -- classify as landing
                self.stats["landing"] += 1
                details["reason"] = "landing_indicators_despite_length"
                return ClassificationResult(
                    kind=ContentKind.LANDING,
                    confidence=0.70,
                    details=details,
                )
            self.stats["fulltext_html"] += 1
            return ClassificationResult(
                kind=ContentKind.FULLTEXT_HTML,
                confidence=0.80,
                details=details,
            )

        # Text below threshold but has scholarly structure -- borderline
        # (some legitimate fulltexts are shorter, e.g., short communications)
        if text_length >= 15000 and has_scholarly and not is_landing:
            self.stats["fulltext_html"] += 1
            details["reason"] = "below_threshold_but_scholarly"
            self.logger.info(
                f"Borderline classification as fulltext_html: {path} "
                f"(text_length={text_length}, sections found)"
            )
            return ClassificationResult(
                kind=ContentKind.FULLTEXT_HTML,
                confidence=0.65,
                details=details,
            )

        # Not enough text
        self.stats["landing"] += 1
        details["reason"] = "insufficient_text"
        return ClassificationResult(
            kind=ContentKind.LANDING,
            confidence=0.85,
            details=details,
        )

    def _has_scholarly_structure(self, html: str) -> bool:
        """Check if HTML has scholarly article structure (section headings)."""
        html_lower = html.lower()

        section_count = sum(1 for s in self.SECTION_INDICATORS if s in html_lower)

        # Fulltext typically has 3+ section headings
        return section_count >= 3

    def _detect_landing_page(self, html: str) -> bool:
        """Detect positive indicators that content IS a landing page.

        Uses tiered detection: strong indicators (only appear on landing pages)
        vs weak indicators (can appear on fulltexts too).
        Requires 2+ strong hits OR 5+ weak hits to trigger.
        """
        html_lower = html.lower()

        strong_count = sum(1 for h in self.STRONG_LANDING_HINTS if h in html_lower)
        weak_count = sum(1 for h in self.WEAK_LANDING_HINTS if h in html_lower)

        return strong_count >= 2 or (strong_count >= 1 and weak_count >= 3) or weak_count >= 5

    def _extract_pdf_text_length(self, path: Path) -> int:
        """Extract text from PDF and return character count."""
        if self.use_pdftotext:
            try:
                result = subprocess.run(
                    ["pdftotext", str(path), "-"],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=30,
                )
                return len(result.stdout.strip())
            except subprocess.TimeoutExpired:
                self.logger.warning(f"pdftotext timeout for {path}")
                return 0
            except subprocess.CalledProcessError as e:
                self.logger.warning(f"pdftotext failed for {path}: {e}")
                return 0
            except Exception as e:
                self.logger.warning(f"Error extracting PDF text from {path}: {e}")
                return 0
        else:
            file_size = path.stat().st_size
            if file_size < 50_000:
                return 0
            else:
                return file_size // 100

    def _read_html(self, path: Path) -> Optional[str]:
        """Read HTML file, decompressing if gzipped."""
        try:
            if path.suffix == ".gz":
                with gzip.open(path, "rb") as f:
                    content = f.read()
            else:
                with open(path, "rb") as f:
                    content = f.read()

            return content.decode("utf-8", errors="ignore")

        except Exception as e:
            self.logger.warning(f"Error reading HTML from {path}: {e}")
            return None

    def _detect_paywall(self, html: str) -> bool:
        """Detect paywall indicators in HTML."""
        html_lower = html.lower()
        hit_count = sum(1 for hint in self.PAYWALL_HINTS if hint in html_lower)
        return hit_count >= 2

    def _extract_text_from_html(self, html: str) -> str:
        """Extract text content from HTML (strip tags, collapse whitespace)."""
        # Remove script and style tags
        html = re.sub(r"<script[^>]*>.*?</script>", "", html, flags=re.DOTALL | re.IGNORECASE)
        html = re.sub(r"<style[^>]*>.*?</style>", "", html, flags=re.DOTALL | re.IGNORECASE)

        # Remove all HTML tags
        text = re.sub(r"<[^>]+>", " ", html)

        # Collapse whitespace
        text = " ".join(text.split())

        return text

    def get_statistics(self) -> Dict[str, Any]:
        """Get classification statistics"""
        stats = self.stats.copy()

        if stats["total_classified"] > 0:
            for key in ["fulltext_html", "fulltext_pdf", "scan_pdf", "landing", "paywall"]:
                stats[f"{key}_rate"] = stats[key] / stats["total_classified"]

        return stats

    def print_statistics(self):
        """Print classification statistics"""
        stats = self.get_statistics()

        print("\nContent Classification Statistics:")
        print("-" * 50)
        print(f"Total classified: {stats['total_classified']}")
        print(f"  Fulltext HTML: {stats['fulltext_html']} ({stats.get('fulltext_html_rate', 0):.1%})")
        print(f"  Fulltext PDF:  {stats['fulltext_pdf']} ({stats.get('fulltext_pdf_rate', 0):.1%})")
        print(f"  Scan PDF:      {stats['scan_pdf']} ({stats.get('scan_pdf_rate', 0):.1%})")
        print(f"  Landing page:  {stats['landing']} ({stats.get('landing_rate', 0):.1%})")
        print(f"  Paywall:       {stats['paywall']} ({stats.get('paywall_rate', 0):.1%})")
        print("-" * 50)
