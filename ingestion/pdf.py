#!/usr/bin/env python3
"""
process/pdf.py — PDF text extraction for SciAI (IMPROVED)

IMPROVEMENTS (Dec 2024):
  - Detects scanned PDFs (high Unicode replacement character ratio)
  - Better pdfplumber settings for cleaner extraction
  - Strips control characters that break PostgreSQL
  - Returns extraction quality metrics
  - Handles font encoding issues gracefully

Usage:
  from process import pdf
  sections = pdf.extract_sections("/path/to/paper.pdf")
  
  # Check extraction quality
  quality = pdf.assess_pdf_quality("/path/to/paper.pdf")
  if quality["is_scanned"]:
      print("PDF appears to be scanned - consider OCR")
"""

import re
import logging
from typing import List, Dict, Optional, Tuple
from pathlib import Path

logger = logging.getLogger(__name__)

# Unicode replacement character - indicates extraction failure
REPLACEMENT_CHAR = '\ufffd'

# Minimum text yield to consider extraction successful
MIN_TEXT_CHARS = 500
MIN_TEXT_PER_PAGE = 100

try:
    import pdfplumber
    HAS_PDFPLUMBER = True
except ImportError:
    pdfplumber = None
    HAS_PDFPLUMBER = False
    logger.warning("pdfplumber not installed - PDF extraction disabled")


def sanitize_text(text: str) -> str:
    """
    Clean extracted text for database storage.
    
    - Removes NUL bytes that break PostgreSQL
    - Removes other control characters
    - Normalizes whitespace
    - Preserves meaningful line breaks
    """
    if not text:
        return ""
    
    # Remove NUL and control characters (except newline/tab)
    # \x00-\x08 = NUL through backspace
    # \x0b = vertical tab
    # \x0c = form feed
    # \x0e-\x1f = shift out through unit separator
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', text)
    
    # Replace multiple spaces/tabs with single space
    text = re.sub(r'[ \t]+', ' ', text)
    
    # Normalize line endings and reduce multiple newlines
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    return text.strip()


def assess_text_quality(text: str) -> Dict:
    """
    Assess extraction quality of text.
    
    Returns:
        {
            "char_count": int,
            "replacement_count": int,
            "replacement_ratio": float,
            "alpha_ratio": float,
            "is_garbage": bool,
            "quality_score": float (0-1, higher is better)
        }
    """
    if not text:
        return {
            "char_count": 0,
            "replacement_count": 0,
            "replacement_ratio": 0.0,
            "alpha_ratio": 0.0,
            "is_garbage": True,
            "quality_score": 0.0,
            "issue": "empty"
        }
    
    char_count = len(text)
    replacement_count = text.count(REPLACEMENT_CHAR)
    replacement_ratio = replacement_count / char_count if char_count > 0 else 0
    
    # Count alphanumeric characters
    alpha_count = len(re.sub(r'[^a-zA-Z0-9]', '', text))
    alpha_ratio = alpha_count / char_count if char_count > 0 else 0
    
    # Determine if garbage
    is_garbage = False
    issue = None
    
    if replacement_ratio > 0.20:  # More than 20% replacement chars
        is_garbage = True
        issue = "high_replacement_chars"
    elif alpha_ratio < 0.30:  # Less than 30% alphanumeric
        is_garbage = True
        issue = "low_alpha_ratio"
    elif char_count < MIN_TEXT_CHARS:
        is_garbage = True
        issue = "too_short"
    
    # Quality score: penalize replacement chars heavily
    quality_score = max(0, (1 - replacement_ratio * 5)) * alpha_ratio
    
    return {
        "char_count": char_count,
        "replacement_count": replacement_count,
        "replacement_ratio": replacement_ratio,
        "alpha_ratio": alpha_ratio,
        "is_garbage": is_garbage,
        "quality_score": quality_score,
        "issue": issue
    }


def extract_text_pdfplumber(path: str) -> Tuple[str, Dict]:
    """
    Extract text from PDF using pdfplumber with optimized settings.
    
    Returns:
        (text, metadata)
        
    metadata includes:
        - page_count
        - chars_per_page (list)
        - extraction_quality
        - is_scanned (bool)
    """
    if not HAS_PDFPLUMBER:
        raise RuntimeError("pdfplumber not installed. pip install pdfplumber")
    
    text_parts = []
    chars_per_page = []
    total_replacement_chars = 0
    
    try:
        with pdfplumber.open(path) as pdf:
            page_count = len(pdf.pages)
            
            for i, page in enumerate(pdf.pages):
                try:
                    # Extract text with tuned tolerance settings
                    # x_tolerance: horizontal distance to merge characters
                    # y_tolerance: vertical distance to merge lines
                    page_text = page.extract_text(
                        x_tolerance=2,      # Slightly higher for better word grouping
                        y_tolerance=3,      # Higher for better line detection
                        layout=False,       # Don't try to preserve layout (causes issues)
                        x_density=7.25,     # Default
                        y_density=13,       # Default
                    ) or ""
                    
                    # Count replacement characters on this page
                    page_replacements = page_text.count(REPLACEMENT_CHAR)
                    total_replacement_chars += page_replacements
                    
                    # Sanitize
                    page_text = sanitize_text(page_text)
                    
                    text_parts.append(page_text)
                    chars_per_page.append(len(page_text))
                    
                except Exception as e:
                    logger.warning(f"Error extracting page {i+1} from {path}: {e}")
                    text_parts.append("")
                    chars_per_page.append(0)
        
        # Combine pages
        full_text = "\n\n".join(text_parts)
        full_text = sanitize_text(full_text)
        
        # Assess quality
        quality = assess_text_quality(full_text)
        
        # Determine if scanned
        # Scanned PDFs typically have:
        # - Very low text per page OR
        # - High replacement character ratio
        avg_chars_per_page = sum(chars_per_page) / len(chars_per_page) if chars_per_page else 0
        is_scanned = (
            avg_chars_per_page < MIN_TEXT_PER_PAGE or
            quality["replacement_ratio"] > 0.10
        )
        
        metadata = {
            "page_count": page_count,
            "chars_per_page": chars_per_page,
            "total_chars": len(full_text),
            "avg_chars_per_page": avg_chars_per_page,
            "replacement_chars": total_replacement_chars,
            "extraction_quality": quality,
            "is_scanned": is_scanned,
        }
        
        return full_text, metadata
        
    except Exception as e:
        logger.error(f"Failed to extract PDF {path}: {e}")
        raise


def extract_sections(path: str) -> List[Dict]:
    """
    Extract text from PDF and return as section list.
    
    This is the main entry point used by runner.py.
    
    Returns:
        List[Dict] with keys: section_id, title, text
        
    If extraction quality is too low, returns empty list or
    a single section marked as low-quality.
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"PDF not found: {path}")
    
    text, metadata = extract_text_pdfplumber(path)
    
    # Check quality
    quality = metadata.get("extraction_quality", {})
    
    if quality.get("is_garbage", False):
        issue = quality.get("issue", "unknown")
        logger.warning(
            f"Low quality extraction for {path}: "
            f"issue={issue}, "
            f"replacement_ratio={quality.get('replacement_ratio', 0):.1%}, "
            f"chars={quality.get('char_count', 0)}"
        )
        
        # Return empty if truly garbage (scanned PDF)
        if metadata.get("is_scanned", False) and quality.get("replacement_ratio", 0) > 0.30:
            logger.warning(f"Skipping scanned PDF with >30% garbage: {path}")
            return []
    
    # For now, return as single section
    # Future: implement section detection (Introduction, Methods, etc.)
    if not text or len(text.strip()) < 100:
        return []
    
    return [{
        "section_id": 0,
        "title": "fulltext",
        "text": text,
    }]


def assess_pdf_quality(path: str) -> Dict:
    """
    Assess PDF extraction quality without full processing.
    
    Useful for pre-filtering or diagnosing issues.
    
    Returns:
        {
            "path": str,
            "page_count": int,
            "total_chars": int,
            "avg_chars_per_page": float,
            "replacement_ratio": float,
            "alpha_ratio": float,
            "quality_score": float,
            "is_scanned": bool,
            "is_garbage": bool,
            "issue": str or None,
            "recommendation": str
        }
    """
    try:
        text, metadata = extract_text_pdfplumber(path)
        quality = metadata.get("extraction_quality", {})
        
        # Determine recommendation
        if metadata.get("is_scanned", False):
            recommendation = "needs_ocr"
        elif quality.get("is_garbage", False):
            recommendation = "check_encoding"
        elif quality.get("quality_score", 0) < 0.7:
            recommendation = "review_manually"
        else:
            recommendation = "ok"
        
        return {
            "path": path,
            "page_count": metadata.get("page_count", 0),
            "total_chars": metadata.get("total_chars", 0),
            "avg_chars_per_page": metadata.get("avg_chars_per_page", 0),
            "replacement_ratio": quality.get("replacement_ratio", 0),
            "alpha_ratio": quality.get("alpha_ratio", 0),
            "quality_score": quality.get("quality_score", 0),
            "is_scanned": metadata.get("is_scanned", False),
            "is_garbage": quality.get("is_garbage", False),
            "issue": quality.get("issue"),
            "recommendation": recommendation,
        }
        
    except Exception as e:
        return {
            "path": path,
            "page_count": 0,
            "total_chars": 0,
            "avg_chars_per_page": 0,
            "replacement_ratio": 0,
            "alpha_ratio": 0,
            "quality_score": 0,
            "is_scanned": False,
            "is_garbage": True,
            "issue": f"extraction_failed: {str(e)[:100]}",
            "recommendation": "check_file",
        }


# ============ CLI for testing ============

if __name__ == "__main__":
    import sys
    import json
    
    if len(sys.argv) < 2:
        print("Usage: python pdf.py <path_to_pdf> [--quality]")
        sys.exit(1)
    
    pdf_path = sys.argv[1]
    
    if "--quality" in sys.argv:
        # Just assess quality
        result = assess_pdf_quality(pdf_path)
        print(json.dumps(result, indent=2))
    else:
        # Extract sections
        sections = extract_sections(pdf_path)
        print(f"Extracted {len(sections)} section(s)")
        for s in sections:
            text_preview = s['text'][:200] + "..." if len(s['text']) > 200 else s['text']
            print(f"\n--- Section {s['section_id']}: {s['title']} ---")
            print(f"Length: {len(s['text'])} chars")
            print(f"Preview: {text_preview}")