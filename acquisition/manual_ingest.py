#!/usr/bin/env python3
"""
manual_ingest.py — Manually ingest a fulltext file for a specific paper.

For papers where automatic acquisition fails (no PMCID, paywalled, image-heavy PDFs),
a human can save the publisher HTML from a browser and feed it through this script.

Usage:
    python manual_ingest.py --pmid 41639440 --file /tmp/nature_paper.html
    python manual_ingest.py --paper-id 2202627 --file /tmp/nature_paper.html
    python manual_ingest.py --pmid 41639440 --file /tmp/paper.html --process
"""

import argparse
import gzip
import hashlib
import logging
import os
import sys
import tempfile
from pathlib import Path

import psycopg
from psycopg.rows import dict_row
from dotenv import load_dotenv, find_dotenv

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("manual_ingest")

STORAGE_ROOT = Path("/ai/data/harvest/fulltext")
PDF_MAGIC = b"%PDF"


def load_dsn() -> str:
    found = find_dotenv(filename=".env", usecwd=True)
    if found:
        load_dotenv(found, override=False)
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "_infra" / ".env"
        if candidate.exists():
            load_dotenv(candidate, override=False)
            break
    dsn = os.getenv("PG_DSN_SCIAI") or os.getenv("PG_DSN")
    if not dsn:
        raise RuntimeError("PG_DSN_SCIAI or PG_DSN not set")
    return dsn


def detect_content_type(content: bytes) -> str:
    if content[:4] == PDF_MAGIC:
        return "pdf"
    if content[:2] == b"\x1f\x8b":
        try:
            head = gzip.decompress(content[:1024])
            if head[:4] == PDF_MAGIC:
                return "pdf"
        except Exception:
            pass
    return "html"


def atomic_write(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        os.write(fd, data)
        os.fsync(fd)
        os.close(fd)
        os.replace(tmp, path)
    except Exception:
        try:
            os.close(fd)
        except Exception:
            pass
        try:
            os.unlink(tmp)
        except Exception:
            pass
        raise


def store_file(content: bytes, content_type: str) -> tuple[str, Path]:
    sha = hashlib.sha256(content).hexdigest()
    d1, d2 = sha[:2], sha[2:4]
    shard = STORAGE_ROOT / d1 / d2
    shard.mkdir(parents=True, exist_ok=True)
    if content_type == "pdf":
        path = shard / f"{sha}.pdf"
        if not path.exists():
            atomic_write(path, content)
    else:
        path = shard / f"{sha}.html.gz"
        if not path.exists():
            atomic_write(path, gzip.compress(content, compresslevel=3))
    return sha, path


def lookup_paper(conn, *, pmid: str | None = None, paper_id: int | None = None) -> dict | None:
    with conn.cursor(row_factory=dict_row) as cur:
        if paper_id:
            cur.execute("SELECT paper_id, pmid, doi, pmcid, title FROM pubmed.papers WHERE paper_id = %s", (paper_id,))
        elif pmid:
            cur.execute("SELECT paper_id, pmid, doi, pmcid, title FROM pubmed.papers WHERE pmid = %s", (pmid,))
        else:
            return None
        return cur.fetchone()


def upsert_fulltexts(conn, paper: dict, sha: str, path: Path, nbytes: int, content_type: str) -> None:
    kind = "fulltext_pdf" if content_type == "pdf" else "fulltext_html"
    ct = "application/pdf" if content_type == "pdf" else "text/xml"
    url = f"manual://{paper['pmid']}"
    with conn.cursor() as cur:
        cur.execute("""
            INSERT INTO ops.fulltexts (paper_id, pmid, doi, pmcid, source, url, kind, sha256, bytes, path, content_type, imported)
            VALUES (%(paper_id)s, %(pmid)s, %(doi)s, %(pmcid)s, 'manual', %(url)s, %(kind)s, %(sha)s, %(bytes)s, %(path)s, %(ct)s, TRUE)
            ON CONFLICT (paper_id) DO UPDATE
                SET source       = 'manual',
                    url          = EXCLUDED.url,
                    kind         = EXCLUDED.kind,
                    sha256       = EXCLUDED.sha256,
                    bytes        = EXCLUDED.bytes,
                    path         = EXCLUDED.path,
                    content_type = EXCLUDED.content_type,
                    imported     = TRUE,
                    updated_at   = now()
        """, dict(paper_id=paper["paper_id"], pmid=paper["pmid"], doi=paper.get("doi"),
                  pmcid=paper.get("pmcid"), url=url, kind=kind, sha=sha,
                  bytes=nbytes, path=str(path), ct=ct))
    conn.commit()


def upsert_docs_files(conn, paper: dict, sha: str, path: Path, nbytes: int, content_type: str) -> None:
    ct = "application/pdf" if content_type == "pdf" else "text/xml"
    with conn.cursor() as cur:
        # Delete existing stale chunks for this paper
        cur.execute("DELETE FROM ops.chunk_embeddings WHERE paper_id = %s", (paper["paper_id"],))
        cur.execute("DELETE FROM ops.chunks WHERE paper_id = %s", (paper["paper_id"],))

        # Upsert docs.files — use sha256 unique constraint
        cur.execute("""
            INSERT INTO docs.files (paper_id, path, sha256, content_type, bytes, source, origin_url, status)
            VALUES (%s, %s, %s, %s, %s, 'manual', %s, NULL)
            ON CONFLICT (sha256) DO UPDATE
                SET status = NULL,
                    paper_id = EXCLUDED.paper_id,
                    path = EXCLUDED.path,
                    bytes = EXCLUDED.bytes,
                    content_type = EXCLUDED.content_type
        """, (str(paper["paper_id"]), str(path), sha, ct, nbytes, f"manual://{paper['pmid']}"))

        # Also clear status on any existing row for this paper_id with a different sha
        cur.execute("""
            UPDATE docs.files SET status = NULL
            WHERE paper_id = %s AND sha256 != %s
        """, (str(paper["paper_id"]), sha))
    conn.commit()


def run_process(paper_id: int) -> None:
    """Run chunk → embed → upload for a single paper."""
    # Import here to avoid heavy deps unless --process is used
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    os.chdir(Path(__file__).resolve().parents[1])
    from ingestion.runner import stage_chunk, stage_embed, stage_upload, load_config

    cfg = load_config()
    # Restrict to just this paper by setting tight limits
    # The stages pick up all pending work, so this will process our paper
    # along with any other pending work (which is fine)
    logger.info(f"Running chunk → embed → upload pipeline")
    stage_chunk(cfg)
    stage_embed(cfg)
    stage_upload(cfg)


def main():
    ap = argparse.ArgumentParser(description="Manually ingest a fulltext file for a paper")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--pmid", help="PubMed ID of the paper")
    group.add_argument("--paper-id", type=int, help="Internal paper_id")
    ap.add_argument("--file", required=True, help="Path to the fulltext file (HTML or PDF)")
    ap.add_argument("--process", action="store_true", help="Run chunk+embed+upload immediately")
    args = ap.parse_args()

    file_path = Path(args.file)
    if not file_path.exists():
        logger.error(f"File not found: {file_path}")
        return 1

    content = file_path.read_bytes()
    if len(content) < 100:
        logger.error(f"File too small ({len(content)} bytes), likely not a valid fulltext")
        return 1

    content_type = detect_content_type(content)
    logger.info(f"Detected content type: {content_type} ({len(content):,} bytes)")

    dsn = load_dsn()
    conn = psycopg.connect(dsn)

    try:
        paper = lookup_paper(conn, pmid=args.pmid, paper_id=args.paper_id)
        if not paper:
            logger.error(f"Paper not found in pubmed.papers")
            return 1

        logger.info(f"Paper: {paper['paper_id']} — {paper['title'][:80]}")

        sha, path = store_file(content, content_type)
        logger.info(f"Stored: {path}")

        upsert_fulltexts(conn, paper, sha, path, len(content), content_type)
        logger.info(f"ops.fulltexts updated (source=manual)")

        upsert_docs_files(conn, paper, sha, path, len(content), content_type)
        logger.info(f"docs.files updated (status=NULL, stale chunks cleared)")

        if args.process:
            run_process(paper["paper_id"])

        logger.info("Done.")
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
