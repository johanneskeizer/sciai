#!/usr/bin/env python3
"""
Step 2 - EFetch details for a PMID list and store raw payloads.
- Reads PMIDs from a text file (one per line).
- Stores raw JSON payloads into {SCHEMA}.rawdata (UPSERT by pmid).
- Optionally dumps per-PMID JSON files under /ai/data/harvest/raw/ for inspection.
Env required: NCBI_EMAIL and PG* (PGHOST, PGPORT, PGDATABASE, PGUSER, PGPASSWORD)
Optional: PUBMED_SCHEMA (default 'pubmed')
Usage:
  python step2_fetch_raw.py --env .env --pmids /ai/data/harvest/pmids/sample.txt --dump /ai/data/harvest/raw
"""
from _infra.config import load_settings
import os, time, json, argparse, pathlib
from typing import Iterable, List, Dict, Any
from dotenv import load_dotenv
from Bio import Entrez
import psycopg
from pathlib import Path

settings = load_settings()
HARVEST_ROOT = Path(
    os.getenv(
        "HARVEST_ROOT",
        str(settings.paths.data_root / "harvest"),
    )
)
DEFAULT_RAW_DIR = HARVEST_ROOT / "raw"

def set_entrez():
    email = os.getenv("NCBI_EMAIL")
    if not email:
        raise RuntimeError("NCBI_EMAIL not set.")
    Entrez.email = email
    Entrez.tool = os.getenv("NCBI_TOOL", "sci-ai-acq")
    api_key = os.getenv("NCBI_API_KEY")
    if api_key:
        Entrez.api_key = api_key

def get_pg_conn():
    """Get PostgreSQL connection for SciAI database."""
    # Use PG_DSN_SCIAI if available, otherwise construct from components
    dsn = os.getenv("PG_DSN_SCIAI")
    if dsn:
        return psycopg.connect(dsn, autocommit=False)
    # Fallback to component-based connection
    return psycopg.connect(
        host=os.getenv("PGHOST", "127.0.0.1"),
        port=os.getenv("PGPORT", "5433"),
        dbname=os.getenv("POSTGRES_DB_SCIAI", "sciai"),
        user=os.getenv("PGUSER", "jk"),
        password=os.getenv("PGPASSWORD", ""),
        autocommit=False
    )

SQL_UPSERT_RAW_TMPL = """
INSERT INTO ops.rawdata (pmid, fetched_at, source, payload)
VALUES (%(pmid)s, now(), %(source)s, %(payload)s::jsonb)
ON CONFLICT (pmid) DO UPDATE
SET fetched_at = now(),
    source     = EXCLUDED.source,
    payload    = EXCLUDED.payload;
"""

def read_pmids(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def efetch(pmids: List[str], batch_size: int = 50, mindelay: float = 0.5, max_retries: int = 3) -> Iterable[Dict[str, Any]]:
    """Yield articles and book articles fetched in batches, retrying transient errors."""
    import socket
    socket.setdefaulttimeout(60.0)  # Set 60 second timeout for all network operations

    total_batches = (len(pmids) + batch_size - 1) // batch_size
    print(f"Starting efetch: {len(pmids)} PMIDs in {total_batches} batches of {batch_size}")

    for i in range(0, len(pmids), batch_size):
        batch = pmids[i : i + batch_size]
        batch_idx = (i // batch_size) + 1
        attempt = 0
        items: List[Dict[str, Any]] = []

        print(f"\n[Batch {batch_idx}/{total_batches}] Fetching {len(batch)} PMIDs (offset {i})...", flush=True)

        while attempt < max_retries:
            attempt += 1
            try:
                print(f"  → Attempt {attempt}: Calling NCBI efetch...", flush=True)
                with Entrez.efetch(db="pubmed", id=",".join(batch), retmode="xml") as handle:
                    record = Entrez.read(handle)
                print(f"  ✓ Response received, parsing...", flush=True)
            except Exception as exc:
                if attempt >= max_retries:
                    print(f"  ✗ FAILED after {attempt} attempts: {exc}", flush=True)
                    raise RuntimeError(f"efetch failed for batch {batch_idx} after {attempt} attempts") from exc
                backoff = mindelay * (2 ** (attempt - 1))
                print(f"  ⚠ Error: {exc}", flush=True)
                print(f"  → Retrying in {backoff:.2f}s...", flush=True)
                time.sleep(backoff)
                continue

            articles = record.get("PubmedArticle", [])
            books = record.get("PubmedBookArticle", [])
            items = list(articles) + list(books)

            if len(items) >= max(1, int(len(batch) * 0.9)) or attempt == max_retries:
                break

            print(f"  ⚠ Only {len(items)}/{len(batch)} records, retrying...", flush=True)
            time.sleep(mindelay * 2)

        print(f"  ✓ Batch {batch_idx}: {len(items)} records (articles={len(articles)}, books={len(books)})", flush=True)

        for item in items:
            yield item

        if batch_idx < total_batches:
            print(f"  → Sleeping {mindelay:.2f}s before next batch...", flush=True)
            time.sleep(mindelay)

def extract_pmid(item: Dict[str, Any]) -> str:
    """Return PMID for either PubmedArticle or PubmedBookArticle payload."""
    medline = item.get("MedlineCitation")
    if isinstance(medline, dict) and medline.get("PMID"):
        return str(medline["PMID"])

    book_doc = item.get("BookDocument")
    if isinstance(book_doc, dict) and book_doc.get("PMID"):
        return str(book_doc["PMID"])

    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default=".env")
    ap.add_argument("--pmids", required=True, help="Path to PMID list (one per line)")
    ap.add_argument(
        "--dump",
        default=str(DEFAULT_RAW_DIR),
        help="Optional folder to dump per-PMID JSON payload (empty string to skip)",
    )
    ap.add_argument("--schema", default=os.getenv("PUBMED_SCHEMA","pubmed"))
    ap.add_argument("--batch-size", type=int, default=50, help="Number of PMIDs per efetch request (default: 50)")
    ap.add_argument("--mindelay", type=float, default=0.5, help="Minimum delay between requests in seconds (default: 0.5)")
    ap.add_argument("--max-retries", type=int, default=3, help="Max retries per batch on transient errors (default: 3)")
    args = ap.parse_args()

    if args.env and os.path.exists(args.env):
        load_dotenv(args.env)
    else:
        load_dotenv()

    set_entrez()
    pmids_raw = read_pmids(args.pmids)
    print(f"Reading {len(pmids_raw)} PMIDs from {args.pmids}")

    seen: set[str] = set()
    pmids: List[str] = []
    for pmid in pmids_raw:
        if pmid not in seen:
            seen.add(pmid)
            pmids.append(pmid)

    duplicates = len(pmids_raw) - len(pmids)
    if duplicates:
        print(f"Skipping {duplicates} duplicate PMIDs")
    if not pmids:
        print("No PMIDs to fetch; exiting.")
        return

    batch_size = max(1, args.batch_size)
    mindelay = max(args.mindelay, 0.0)
    max_retries = max(1, args.max_retries)

    print(f"Fetching {len(pmids)} PMIDs in batches of {batch_size} (delay {mindelay:.2f}s, max retries {max_retries})")

    arts = efetch(pmids, batch_size=batch_size, mindelay=mindelay, max_retries=max_retries)
    schema = args.schema or os.getenv("PUBMED_SCHEMA","pubmed")
    sql = SQL_UPSERT_RAW_TMPL.format(schema=schema)

    if args.dump:
        dump_path = pathlib.Path(args.dump)
        dump_path.mkdir(parents=True, exist_ok=True)
    else:
        dump_path = None

    count = 0
    article_count = 0
    book_count = 0

    with get_pg_conn() as conn:
        with conn.cursor() as cur:
            for art in arts:
                pmid = extract_pmid(art)
                if not pmid:
                    continue
                if art.get("BookDocument"):
                    book_count += 1
                else:
                    article_count += 1
                payload = json.dumps(art, ensure_ascii=False)
                cur.execute(sql, {"pmid": pmid, "source":"efetch", "payload": payload})
                count += 1
                if dump_path:
                    with open(dump_path / f"{pmid}.json", "w", encoding="utf-8") as f:
                        f.write(payload)
            conn.commit()
    print(f"Upserted raw payloads for {count} PMIDs into {schema}.rawdata (articles={article_count}, books={book_count})")
    if args.dump:
        print(f"Also dumped JSON files into: {args.dump}")

if __name__ == "__main__":
    main()
