#!/usr/bin/env python3
"""
Step 1 - ESearch PMIDs for Parkinson's Disease x Nicotine (requests-based).
Writes a dated PMID list into /ai/data/harvest/pmids/ (configurable) and prints the count.

Env required in .env at runtime cwd:
  NCBI_EMAIL=you@example.com
Optional:
  NCBI_API_KEY=xxxxxxxx  (gets you higher limits)

Usage:
  python step1_pmids.py --env .env --outdir /ai/data/harvest/pmids --prefix PD_Nicotine --limit 10
"""
import os
import sys
import argparse
import datetime
import time
from typing import List
from pathlib import Path
import textwrap

from _infra.config import load_settings

import psycopg
from psycopg.rows import tuple_row
from urllib.parse import urlencode
import requests
from dotenv import load_dotenv

settings = load_settings()
db_url = settings.pg_url_for_app('sciai')  # or settings.db.url


SCRIPT_DIR = Path(__file__).resolve().parent
HARVEST_ROOT = Path(
    os.getenv(
        "HARVEST_ROOT",
        str(settings.paths.data_root / "harvest"),
    )
)
DEFAULT_PMID_DIR = HARVEST_ROOT / "pmids"
DEFAULT_QUERY_FILE = Path(
    os.getenv(
        "PMID_QUERY_FILE",
        str(SCRIPT_DIR / "default_query.txt"),
    )
)
DEFAULT_QUERY_FALLBACK = textwrap.dedent(
    """
    (
      "Parkinson Disease"[MeSH Terms] OR parkinson*[Title/Abstract]
    )
    AND
    (
      nicotine[Title/Abstract] OR nicotinic[Title/Abstract] OR smoking[Title/Abstract] OR tobacco[Title/Abstract]
    )
    """
).strip()


def load_default_query() -> str:
    if DEFAULT_QUERY_FILE.exists():
        data = DEFAULT_QUERY_FILE.read_text(encoding="utf-8").strip()
        if data:
            return data
    return DEFAULT_QUERY_FALLBACK


def open_conn():
    dsn = os.getenv("PG_DSN")
    if not dsn:
        dsn = settings.pg_url_for_app("sciai").replace(
            "postgresql+psycopg2", "postgresql", 1
        )
        os.environ["PG_DSN"] = dsn
    return psycopg.connect(dsn)


def create_batch(conn, source="pubmed", query=None, note=None) -> int:
    with conn.cursor(row_factory=tuple_row) as cur:
        cur.execute(
            "INSERT INTO ops.batches(source, query, note) VALUES (%s,%s,%s) RETURNING batch_id",
            (source, query, note),
        )
        bid = cur.fetchone()[0]
    conn.commit()
    return bid

DEFAULT_QUERY = load_default_query()
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"

def clean_query(q: str) -> str:
    return " ".join((q or "").split())

def esearch_all_pmids(query: str, email: str, api_key: str|None, retmax: int = 500, limit: int = 0, mindelay: float = 0.34) -> List[str]:
    pmids: List[str] = []
    retstart = 0
    while True:
        params = {
            "db": "pubmed",
            "term": query,
            "retmode": "json",
            "retmax": retmax,
            "retstart": retstart,
            "email": email,
            "tool": os.getenv("NCBI_TOOL", "sci-ai-acq"),
        }
        if api_key:
            params["api_key"] = api_key

        # Build URL explicitly for easier debugging if needed
        url = f"{EUTILS}?{urlencode(params)}"
        r = requests.get(url, timeout=30)
        if r.status_code != 200:
            sys.stderr.write(f"[ESearch {r.status_code}] {r.reason}\n{r.text[:500]}\n")
            raise SystemExit(1)

        js = r.json()
        ids = js.get("esearchresult", {}).get("idlist", [])
        pmids.extend(ids)

        if limit and len(pmids) >= limit:
            return pmids[:limit]

        if len(ids) < retmax:
            break

        retstart += retmax
        time.sleep(mindelay)  # be polite
    return pmids

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default=".env")
    ap.add_argument("--query", default=DEFAULT_QUERY)
    ap.add_argument("--outdir", default=str(DEFAULT_PMID_DIR))
    ap.add_argument("--prefix", default="download_pmid_")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    # Load env
    if args.env and os.path.exists(args.env):
        load_dotenv(args.env)
    else:
        load_dotenv()

    conn = open_conn()
    batch_id = create_batch(conn, source="pubmed", query=args.query)
    
    try:
        batch_id = create_batch(conn, source="pubmed", query=args.query)
    except psycopg.Error as exc:
        raise RuntimeError(f"create_batch failed: {exc.pgerror}") from exc
    
    os.environ["BATCH_ID"] = str(batch_id)

    email = os.getenv("NCBI_EMAIL")
    if not email:
        print("ERROR: NCBI_EMAIL is not set in environment (.env).", file=sys.stderr)
        raise SystemExit(2)
    api_key = os.getenv("NCBI_API_KEY")

    q = clean_query(args.query)
    # Minimal connectivity test: trivial query
    # (uncomment if you still see errors)
    # _ = esearch_all_pmids("parkinson", email, api_key, retmax=1, limit=1)

    pmids = esearch_all_pmids(q, email, api_key, retmax=500, limit=args.limit)
    print(f"Found {len(pmids)} PMIDs")

    os.makedirs(args.outdir, exist_ok=True)
    date = datetime.datetime.now().strftime("%Y%m%d")
    prefix = args.prefix.rstrip("_")
    outpath = os.path.join(args.outdir, f"{prefix}_{date}.txt")
    with open(outpath, "w", encoding="utf-8") as f:
        for p in pmids:
            f.write(p + "\n")
    print(f"Wrote PMID list to {outpath}")

if __name__ == "__main__":
    main()
