#!/usr/bin/env python3
"""
Content classifier - extracts and improves classification logic from step7_classify_prepare.py

This component classifies downloaded content into:
- fulltext_html: HTML with substantial text content
- fulltext_pdf: PDF with extractable text
- scan_pdf: Scanned PDF with little/no text
- landing: Landing page without full content
- paywall: Behind a paywall

Classification is important for:
1. Filtering out low-quality content
2. Prioritizing content types for ingestion
3. Identifying papers that need better sources
"""
import gzip
import logging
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
    - Text length
    - Paywall indicators
    - PDF characteristics (scanned vs text)
    """
    
    # Thresholds for classification
    HTML_FULLTEXT_MIN_LENGTH = 5000  # chars
    PDF_FULLTEXT_MIN_LENGTH = 200   # chars
    
    PAYWALL_HINTS = (
        "subscribe",
        "purchase",
        "paywall",
        "sign in to access",
        "access through your institution",
        "log in to view",
        "subscription required",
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
        content_type: Optional[str] = None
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
                details={"error": "file not found"}
            )
        
        # Determine if PDF or HTML based on extension and content type
        is_pdf = self._is_pdf(path, content_type)
        
        if is_pdf:
            return self._classify_pdf(path)
        else:
            return self._classify_html(path)
    
    def _is_pdf(self, path: Path, content_type: Optional[str]) -> bool:
        """Determine if file is a PDF"""
        # Check extension
        if path.suffix.lower() == ".pdf":
            return True
        
        # Check content type
        if content_type and "pdf" in content_type.lower():
            return True
        
        # Check magic bytes
        try:
            with open(path, "rb") as f:
                magic = f.read(4)
                if magic == b"%PDF":
                    return True
        except Exception:
            pass
        
        return False
    
    def _classify_pdf(self, path: Path) -> ClassificationResult:
        """
        Classify a PDF file.
        
        Returns:
            - fulltext_pdf: PDF with extractable text
            - scan_pdf: Scanned PDF with little/no text
        """
        # Extract text length
        text_length = self._extract_pdf_text_length(path)
        
        if text_length < self.pdf_min_length:
            # Likely a scanned PDF or empty
            self.stats["scan_pdf"] += 1
            return ClassificationResult(
                kind=ContentKind.SCAN_PDF,
                confidence=0.90,
                details={
                    "text_length": text_length,
                    "reason": "insufficient_text"
                }
            )
        else:
            # Good PDF with text
            self.stats["fulltext_pdf"] += 1
            return ClassificationResult(
                kind=ContentKind.FULLTEXT_PDF,
                confidence=0.95,
                details={
                    "text_length": text_length,
                }
            )
    
    def _classify_html(self, path: Path) -> ClassificationResult:
        """
        Classify an HTML file (possibly gzipped).
        
        Returns:
            - paywall: Contains paywall indicators
            - fulltext_html: HTML with substantial text
            - landing: HTML without full content
        """
        # Read and decompress if needed
        html_content = self._read_html(path)
        
        if html_content is None:
            return ClassificationResult(
                kind=ContentKind.LANDING,
                confidence=0.5,
                details={"error": "could not read HTML"}
            )
        
        # Check for paywall
        if self._detect_paywall(html_content):
            self.stats["paywall"] += 1
            return ClassificationResult(
                kind=ContentKind.PAYWALL,
                confidence=0.90,
                details={"reason": "paywall_detected"}
            )
        
        # Extract text content (strip HTML tags)
        text = self._extract_text_from_html(html_content)
        text_length = len(text)
        
        # Classify based on length
        if text_length >= self.html_min_length:
            self.stats["fulltext_html"] += 1
            return ClassificationResult(
                kind=ContentKind.FULLTEXT_HTML,
                confidence=0.85,
                details={"text_length": text_length}
            )
        else:
            self.stats["landing"] += 1
            return ClassificationResult(
                kind=ContentKind.LANDING,
                confidence=0.80,
                details={
                    "text_length": text_length,
                    "reason": "insufficient_text"
                }
            )
    
    def _extract_pdf_text_length(self, path: Path) -> int:
        """
        Extract text from PDF and return character count.
        
        Uses pdftotext if available, otherwise basic heuristic.
        """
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
            # Fallback: estimate based on file size
            # Rough heuristic: text PDFs are usually >100KB
            file_size = path.stat().st_size
            if file_size < 50_000:  # <50KB
                return 0
            else:
                # Assume proportional to size (very rough)
                return file_size // 100
    
    def _read_html(self, path: Path) -> Optional[str]:
        """
        Read HTML file, decompressing if gzipped.
        
        Returns:
            HTML content as string, or None on error
        """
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
        """
        Detect paywall indicators in HTML.
        
        Args:
            html: HTML content as string
        
        Returns:
            True if paywall detected
        """
        html_lower = html.lower()
        
        for hint in self.PAYWALL_HINTS:
            if hint in html_lower:
                return True
        
        return False
    
    def _extract_text_from_html(self, html: str) -> str:
        """
        Extract text content from HTML.
        
        Simple approach: join whitespace-separated words.
        This gives a rough estimate of content length.
        
        For more sophisticated parsing, could use BeautifulSoup,
        but this is sufficient for classification.
        """
        # Very basic: strip tags and collapse whitespace
        import re
        
        # Remove script and style tags
        html = re.sub(r'<script[^>]*>.*?</script>', '', html, flags=re.DOTALL | re.IGNORECASE)
        html = re.sub(r'<style[^>]*>.*?</style>', '', html, flags=re.DOTALL | re.IGNORECASE)
        
        # Remove all HTML tags
        text = re.sub(r'<[^>]+>', ' ', html)
        
        # Collapse whitespace
        text = ' '.join(text.split())
        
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
