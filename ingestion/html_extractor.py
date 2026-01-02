from __future__ import annotations

import gzip
import logging
import re
import warnings
from pathlib import Path
from typing import List, Dict

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

try:
    from bs4 import MarkupResemblesLocatorWarning
    warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)
except ImportError:
    pass

logger = logging.getLogger(__name__)

# Common noisy blocks we prefer to drop before extracting text
_BLOCK_SELECTORS = (
    ".header",
    ".footer",
    ".navbar",
    ".menu",
    ".cookie",
    ".advert",
    ".sidebar",
    ".advertisement",
    "#cookie-banner",
    "#nav",
    "#footer",
)

# Tags to remove entirely
_REMOVE_TAGS = ("script", "style", "nav", "footer", "header", "aside", "noscript", "iframe")


def _looks_xml(raw: str) -> bool:
    """Check if content looks like XML rather than HTML."""
    head = raw.strip()[:500].lower()
    return (
        head.startswith("<?xml") or 
        "xmlns" in head or 
        head.startswith("<article") or 
        head.startswith("<rss") or
        "<article-meta>" in head or
        "<front>" in head  # JATS XML
    )


def _read_file(source: str) -> str:
    """Read file content, handling gzip compression."""
    path = Path(source)
    
    if not path.is_file():
        # Assume it's raw HTML string
        return source
    
    # Handle gzipped files
    if path.suffix == ".gz" or str(path).endswith(".html.gz"):
        try:
            with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as fh:
                content = fh.read()
                logger.debug(f"Read {len(content):,} chars from gzipped file: {path}")
                return content
        except Exception as e:
            logger.warning(f"Failed to read gzipped file {path}: {e}")
            # Try reading as binary and decoding
            try:
                with gzip.open(path, "rb") as fh:
                    content = fh.read().decode("utf-8", errors="ignore")
                    return content
            except Exception as e2:
                logger.error(f"Failed to read gzipped file even as binary {path}: {e2}")
                return ""
    
    # Regular file
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception as e:
        logger.warning(f"Failed to read file {path}: {e}")
        return ""


def _extract_with_parser(raw: str, parser: str) -> str:
    """Extract text using specified BeautifulSoup parser."""
    try:
        soup = BeautifulSoup(raw, parser)
        
        # Remove noisy tags
        for tag in _REMOVE_TAGS:
            for node in soup.find_all(tag):
                node.decompose()
        
        # Remove noisy selectors
        for selector in _BLOCK_SELECTORS:
            try:
                for node in soup.select(selector):
                    node.decompose()
            except:
                pass  # Invalid selector for this parser
        
        # Get text
        text = soup.get_text("\n")
        return text
        
    except Exception as e:
        logger.debug(f"Parser {parser} failed: {e}")
        return ""


def _is_pdf_content(raw: str) -> bool:
    """Check if content is actually a PDF (misnamed file)."""
    head = raw.strip()[:20]
    return head.startswith("%PDF-")


def html_to_text(path_or_html: str) -> str:
    """
    Return readable text extracted from a HTML or XML document.
    
    Handles:
    - Plain HTML files
    - Gzipped HTML files (.html.gz)
    - XML/JATS documents
    - Raw HTML strings
    - Misnamed PDFs (detected and routed to PDF extractor)
    """
    raw = _read_file(path_or_html)
    
    if not raw:
        logger.warning(f"Empty content from: {path_or_html[:100]}")
        return ""
    
    raw_len = len(raw)
    logger.debug(f"Processing {raw_len:,} chars from {path_or_html[:80]}...")
    
    # Check for misnamed PDF files
    if _is_pdf_content(raw):
        logger.warning(f"File contains PDF content but has HTML extension: {path_or_html}")
        # Try to extract with PDF extractor
        try:
            from . import pdf as pdfmod
            # For misnamed files, we need to save temporarily and extract
            import tempfile
            import os
            
            # Write to temp file with .pdf extension
            with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as tmp:
                # Write as bytes
                if isinstance(raw, str):
                    tmp.write(raw.encode('latin-1', errors='ignore'))
                else:
                    tmp.write(raw)
                tmp_path = tmp.name
            
            try:
                sections = pdfmod.extract_sections(tmp_path)
                if sections and sections[0].get('text'):
                    logger.info(f"Successfully extracted PDF from misnamed HTML file")
                    return sections[0]['text']
            finally:
                os.unlink(tmp_path)
        except Exception as e:
            logger.error(f"Failed to extract misnamed PDF: {e}")
        
        return ""  # Can't extract PDF content as HTML
    
    # Determine parser
    is_xml = _looks_xml(raw)
    
    # Try parsers in order of preference
    if is_xml:
        parsers = ["lxml-xml", "lxml", "html.parser"]
    else:
        parsers = ["lxml", "html.parser", "html5lib"]
    
    text = ""
    for parser in parsers:
        try:
            text = _extract_with_parser(raw, parser)
            if text and len(text.strip()) > 100:
                break
        except Exception as e:
            logger.debug(f"Parser {parser} raised exception: {e}")
            continue
    
    if not text:
        # Last resort: regex-based extraction
        logger.warning(f"All parsers failed for {path_or_html[:80]}, trying regex fallback")
        text = _regex_extract(raw)
    
    # Clean up
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = text.strip()
    
    # Log extraction quality
    if raw_len > 10000 and len(text) < 500:
        logger.warning(
            f"Low extraction yield: {len(text):,} chars from {raw_len:,} char input "
            f"({100*len(text)/raw_len:.1f}%) - {path_or_html[:60]}"
        )
    
    return text


def _regex_extract(raw: str) -> str:
    """Fallback: extract text using regex (strip all tags)."""
    # Remove script/style content
    text = re.sub(r'<script[^>]*>.*?</script>', '', raw, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r'<style[^>]*>.*?</style>', '', text, flags=re.DOTALL | re.IGNORECASE)
    
    # Remove all tags
    text = re.sub(r'<[^>]+>', ' ', text)
    
    # Decode common entities
    text = text.replace('&nbsp;', ' ')
    text = text.replace('&amp;', '&')
    text = text.replace('&lt;', '<')
    text = text.replace('&gt;', '>')
    text = text.replace('&quot;', '"')
    
    # Clean whitespace
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()


def extract_sections(path_or_html: str) -> List[Dict]:
    """
    Return list of sections for HTML docs.
    
    For now returns single section with full text.
    Future: could parse section headers (Introduction, Methods, etc.)
    """
    text = html_to_text(path_or_html)
    
    if not text:
        logger.warning(f"No text extracted from: {path_or_html[:80]}")
        return []
    
    if len(text) < 100:
        logger.warning(f"Very short extraction ({len(text)} chars): {path_or_html[:80]}")
        return []
    
    return [{"text": text, "section_id": None, "title": "fulltext"}]


# ============ CLI for testing ============

if __name__ == "__main__":
    import sys
    
    logging.basicConfig(level=logging.DEBUG)
    
    if len(sys.argv) < 2:
        print("Usage: python html.py <path_to_html_or_gz>")
        sys.exit(1)
    
    path = sys.argv[1]
    print(f"Testing extraction from: {path}")
    print("=" * 60)
    
    sections = extract_sections(path)
    
    if not sections:
        print("ERROR: No sections extracted!")
        sys.exit(1)
    
    text = sections[0]["text"]
    print(f"Extracted {len(text):,} characters")
    print("-" * 60)
    print("First 500 chars:")
    print(text[:500])
    print("-" * 60)
    print("Last 500 chars:")
    print(text[-500:])
    
    text = sections[0]["text"]
    print(f"Extracted {len(text):,} characters")
    print("-" * 60)
    print("First 500 chars:")
    print(text[:500])
    print("-" * 60)
    print("Last 500 chars:")
    print(text[-500:])
