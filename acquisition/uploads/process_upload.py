#!/usr/bin/env python3
"""
process_upload.py - Process uploaded documents and store in PostgreSQL
Supports PDF, TXT, MD, HTML, and DOCX files.
"""
import os
import sys
import hashlib
import logging
from pathlib import Path
from typing import Optional, Dict, Any, List
from datetime import datetime

from store import db as dbh
from _infra.config import load_settings

settings = load_settings()

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("UploadProcessor")

# ---------- Text Extraction ----------

def extract_text_from_pdf(file_path: Path) -> tuple[str, int]:
    """Extract text from PDF file."""
    try:
        import PyPDF2

        text_parts = []
        with open(file_path, 'rb') as f:
            pdf = PyPDF2.PdfReader(f)
            page_count = len(pdf.pages)

            for page in pdf.pages:
                text_parts.append(page.extract_text())

        return '\n\n'.join(text_parts), page_count
    except Exception as e:
        logger.error(f"PDF extraction failed: {e}")
        return "", 0


def extract_text_from_docx(file_path: Path) -> str:
    """Extract text from DOCX file."""
    try:
        from docx import Document

        doc = Document(file_path)
        text_parts = [para.text for para in doc.paragraphs if para.text.strip()]
        return '\n\n'.join(text_parts)
    except Exception as e:
        logger.error(f"DOCX extraction failed: {e}")
        return ""


def extract_text_from_html(file_path: Path) -> str:
    """Extract text from HTML file."""
    try:
        from bs4 import BeautifulSoup

        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            soup = BeautifulSoup(f.read(), 'html.parser')

            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()

            text = soup.get_text(separator='\n', strip=True)
            # Clean up whitespace
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            return '\n\n'.join(lines)
    except Exception as e:
        logger.error(f"HTML extraction failed: {e}")
        return ""


def extract_text(file_path: Path, file_type: str) -> tuple[str, Optional[int]]:
    """
    Extract text from file based on type.
    Returns (text, page_count)
    """
    if file_type == 'pdf':
        return extract_text_from_pdf(file_path)
    elif file_type == 'docx':
        text = extract_text_from_docx(file_path)
        return text, None
    elif file_type == 'html':
        text = extract_text_from_html(file_path)
        return text, None
    elif file_type in ('txt', 'md'):
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read(), None
    else:
        raise ValueError(f"Unsupported file type: {file_type}")


# ---------- Chunking ----------

def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[Dict[str, Any]]:
    """
    Split text into overlapping chunks.
    Returns list of {text, char_start, char_end, chunk_index}
    """
    if not text or len(text) < chunk_size:
        return [{
            'text': text,
            'char_start': 0,
            'char_end': len(text),
            'chunk_index': 0,
            'section': 'full'
        }]

    chunks = []
    start = 0
    chunk_index = 0

    while start < len(text):
        end = start + chunk_size

        # Try to break at sentence boundary
        if end < len(text):
            # Look for sentence end within last 200 chars
            search_start = max(start, end - 200)
            last_period = text.rfind('.', search_start, end)
            last_newline = text.rfind('\n', search_start, end)

            break_point = max(last_period, last_newline)
            if break_point > start:
                end = break_point + 1

        chunk_text = text[start:end].strip()

        if chunk_text:
            chunks.append({
                'text': chunk_text,
                'char_start': start,
                'char_end': end,
                'chunk_index': chunk_index,
                'section': f'chunk_{chunk_index}'
            })
            chunk_index += 1

        # Move start forward with overlap
        start = end - overlap if end < len(text) else end

    return chunks


# ---------- Database Operations ----------

def ensure_schema():
    """Create database schema if it doesn't exist."""
    schema_file = Path(__file__).parent / "schema.sql"

    with dbh.connect() as conn:
        with conn.cursor() as cur:
            with open(schema_file, 'r') as f:
                cur.execute(f.read())
        conn.commit()

    logger.info("Schema ensured")


def compute_hash(file_path: Path) -> str:
    """Compute SHA256 hash of file."""
    sha256 = hashlib.sha256()
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            sha256.update(chunk)
    return sha256.hexdigest()


def store_document(file_path: Path, metadata: Optional[Dict[str, Any]] = None) -> Optional[int]:
    """
    Process and store uploaded document.
    Returns document_id if successful, None otherwise.
    """
    file_path = Path(file_path)

    if not file_path.exists():
        logger.error(f"File not found: {file_path}")
        return None

    # Determine file type
    ext = file_path.suffix.lower().lstrip('.')
    if ext not in ('pdf', 'txt', 'md', 'html', 'docx'):
        logger.error(f"Unsupported file type: {ext}")
        return None

    # Compute hash
    content_hash = compute_hash(file_path)

    # Check if already exists
    with dbh.connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id FROM uploads.documents WHERE content_hash = %s",
                (content_hash,)
            )
            existing = cur.fetchone()
            if existing:
                logger.info(f"Document already exists with id={existing[0]}")
                return existing[0]

    # Extract text
    logger.info(f"Extracting text from {file_path.name}...")
    text, page_count = extract_text(file_path, ext)

    if not text:
        logger.error("No text extracted from file")
        return None

    # Metadata
    metadata = metadata or {}
    title = metadata.get('title', file_path.stem)
    uploaded_by = metadata.get('uploaded_by', 'unknown')

    # Stats
    file_size = file_path.stat().st_size
    word_count = len(text.split())

    # Store document
    import json as json_lib
    with dbh.connect() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO uploads.documents (
                    filename, original_filename, file_type, content_hash,
                    title, content_text, metadata, uploaded_by,
                    file_size_bytes, page_count, word_count
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
            """, (
                file_path.name,
                file_path.name,
                ext,
                content_hash,
                title,
                text,
                json_lib.dumps(metadata),  # Convert dict to JSON string
                uploaded_by,
                file_size,
                page_count,
                word_count
            ))
            document_id = cur.fetchone()[0]
        conn.commit()

    logger.info(f"Stored document id={document_id}, {word_count} words, {file_size} bytes")

    # Chunk text
    logger.info("Chunking text...")
    chunks = chunk_text(text, chunk_size=1000, overlap=200)

    # Store chunks
    with dbh.connect() as conn:
        with conn.cursor() as cur:
            for chunk in chunks:
                cur.execute("""
                    INSERT INTO uploads.chunks (
                        document_id, chunk_index, section, text,
                        char_start, char_end
                    )
                    VALUES (%s, %s, %s, %s, %s, %s)
                """, (
                    document_id,
                    chunk['chunk_index'],
                    chunk['section'],
                    chunk['text'],
                    chunk['char_start'],
                    chunk['char_end']
                ))
        conn.commit()

    logger.info(f"Created {len(chunks)} chunks")

    return document_id


# ---------- Main ----------

def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Process uploaded document")
    parser.add_argument("file_path", help="Path to file to upload")
    parser.add_argument("--title", help="Document title")
    parser.add_argument("--author", help="Document author")
    parser.add_argument("--tags", help="Comma-separated tags")
    parser.add_argument("--user", default="cli", help="Uploaded by user")

    args = parser.parse_args()

    # Ensure schema
    ensure_schema()

    # Build metadata
    metadata = {
        'uploaded_by': args.user
    }
    if args.title:
        metadata['title'] = args.title
    if args.author:
        metadata['author'] = args.author
    if args.tags:
        metadata['tags'] = [t.strip() for t in args.tags.split(',')]

    # Process document
    doc_id = store_document(args.file_path, metadata)

    if doc_id:
        logger.info(f"✓ Document uploaded successfully (id={doc_id})")
        print(f"UPLOAD_SUCCESS document_id={doc_id}")
    else:
        logger.error("✗ Upload failed")
        print("UPLOAD_FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
