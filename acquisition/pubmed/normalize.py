#!/usr/bin/env python3
"""
Normalize PubMed raw records into:
  - pubmed.papers (upsert)
  - pubmed.mesh   (replace per PMID)
  - pubmed.authors (dimension: unique persons/collectives; upsert)
  - pubmed.authorships (junction: (pmid, author_id, author_name); replace per PMID)

By default, runs in INCREMENTAL mode: only processes records from ops.rawdata
that are not yet in pubmed.papers. Use --force to re-process all records.

Env (.env):
  PGHOST, PGPORT, POSTGRES_DB_SCIAI, PGUSER, PGPASSWORD
  PUBMED_SCHEMA=pubmed  (default)

Usage:
  python normalize.py                           # Incremental: only new records
  python normalize.py --force                   # Re-process all records
  python normalize.py --force --limit 1000      # Re-process first 1000 records
  python normalize.py --pmids /path/to/list.txt # Process specific PMIDs
"""
from _infra.config import load_settings
import os, sys, json, argparse, re, unicodedata
from typing import Any, Dict, List, Tuple, Optional
import psycopg
from dotenv import load_dotenv

settings = load_settings()
def _norm_ascii(s: Optional[str]) -> str:
    if not s: return ""
    s = unicodedata.normalize("NFKD", s).encode("ascii","ignore").decode("ascii")
    return " ".join(s.lower().split())

def author_key(a: Dict[str,Any]) -> Tuple[str,bool,str]:
    """Return (author_key, is_collective, display_name)."""
    orcid = a.get("orcid")
    full  = a.get("full_name")
    last  = a.get("last_name")
    fore  = a.get("fore_name")
    init  = a.get("initials")
    is_coll = bool(full and not (last or fore))
    if orcid:
        return f"orcid:{orcid.lower()}", is_coll, (full or ", ".join([p for p in [last, fore] if p]) or "")
    if is_coll:
        return f"coll:{_norm_ascii(full)}", True, full or ""
    disp = full or ", ".join([p for p in [last, fore] if p]) or ""
    key  = "name:" + "|".join([_norm_ascii(last), _norm_ascii(fore), _norm_ascii(init)])
    return key, False, disp

def get_pg():
    # Use PG_DSN_SCIAI if available, otherwise construct from components
    dsn = os.getenv("PG_DSN_SCIAI")
    if dsn:
        return psycopg.connect(dsn, autocommit=False)
    # Fallback to component-based connection
    return psycopg.connect(
        host=os.getenv("PGHOST","127.0.0.1"),
        port=os.getenv("PGPORT","5433"),
        dbname=os.getenv("POSTGRES_DB_SCIAI", "sciai"),
        user=os.getenv("PGUSER", "jk"),
        password=os.getenv("PGPASSWORD", ""),
        autocommit=False
    )

def parse_pubdate(node: Dict[str,Any]) -> Optional[int]:
    # PubDate variants in Article/JournalIssue or BookDocument
    if not node: return None
    y = node.get("Year") or node.get("MedlineDate")
    if not y: return None
    m = re.search(r"(18|19|20|21)\d{2}", str(y))
    return int(m.group(0)) if m else None

def _extract_mesh(mesh_list: Any, pmid: str) -> List[Dict[str, Any]]:
    if not isinstance(mesh_list, list):
        return []

    merged: Dict[str, Dict[str, Any]] = {}
    for mh in mesh_list:
        if not isinstance(mh, dict):
            continue

        descriptor = mh.get("DescriptorName")
        if isinstance(descriptor, dict):
            desc = (descriptor.get("_") or "").strip() or None
            d_major = descriptor.get("MajorTopicYN") == "Y"
        elif isinstance(descriptor, str):
            desc = descriptor.strip() or None
            d_major = False
        else:
            desc = None
            d_major = False
        if not desc:
            continue

        entry = merged.setdefault(
            desc,
            {
                "pmid": pmid,
                "descriptor": desc,
                "qualifiers": set(),
                "is_major": False,
            },
        )
        if d_major:
            entry["is_major"] = True

        qualifiers = mh.get("QualifierName", [])
        if not isinstance(qualifiers, list):
            qualifiers = [qualifiers] if qualifiers else []

        has_qualifiers = False
        for qual in qualifiers:
            if isinstance(qual, dict):
                qname = (qual.get("_") or "").strip() or None
                if qual.get("MajorTopicYN") == "Y":
                    entry["is_major"] = True
            else:
                qname = str(qual).strip() or None
            if not qname:
                continue
            has_qualifiers = True
            entry["qualifiers"].add(qname)

        if not has_qualifiers:
            # ensure we record that at least one entry existed without qualifiers
            entry.setdefault("_had_plain", True)

    mesh: List[Dict[str, Any]] = []
    for desc, entry in merged.items():
        qualifiers = sorted(entry.get("qualifiers", []))
        qualifier_value = "; ".join(qualifiers) if qualifiers else None
        mesh.append(
            {
                "pmid": pmid,
                "descriptor": desc,
                "qualifier": qualifier_value,
                "is_major": bool(entry.get("is_major")),
            }
        )

    return mesh


def parse_article(payload: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return (paper, authors, mesh) from one raw payload (Article or Book)."""

    if "MedlineCitation" in payload:
        med = payload.get("MedlineCitation", {}) or {}
        pmid = str(med.get("PMID", ""))
        article = med.get("Article", {}) or {}

        title = article.get("ArticleTitle")
        if isinstance(title, list):
            title = " ".join([str(t) for t in title])

        journal = None
        journal_info = article.get("Journal") or {}
        if isinstance(journal_info, dict):
            journal = journal_info.get("ISOAbbreviation") or journal_info.get("Title")
            issue = journal_info.get("JournalIssue") or {}
            year = parse_pubdate(issue.get("PubDate") or {})
        else:
            year = None

        doi = None
        elocs = article.get("ELocationID", [])
        if isinstance(elocs, list):
            for loc in elocs:
                if isinstance(loc, dict):
                    if loc.get("EIdType", "").lower() == "doi" and loc.get("_"):
                        doi = str(loc["_"]).strip()
                        break
                elif isinstance(loc, str):
                    loc_str = loc.strip()
                    if re.match(r'^10\.\d{4,}/', loc_str):
                        doi = loc_str
                        break
        # Fallback: check ArticleIdList in PubmedData
        pubmed_data = payload.get("PubmedData", {}) or {}
        id_list = pubmed_data.get("ArticleIdList", [])
        if not doi:
            if isinstance(id_list, list):
                for aid in id_list:
                    aid_str = str(aid).strip()
                    if re.match(r'^10\.\d{4,}/', aid_str):
                        doi = aid_str
                        break

        # Extract PMCID from ArticleIdList
        pmcid = None
        if isinstance(id_list, list):
            for aid in id_list:
                aid_str = str(aid).strip()
                if re.match(r'^PMC\d+$', aid_str):
                    pmcid = aid_str
                    break

        abstract = None
        abstract_node = article.get("Abstract")
        if isinstance(abstract_node, dict):
            texts = abstract_node.get("AbstractText")
            parts: List[str] = []
            if isinstance(texts, list):
                for entry in texts:
                    if isinstance(entry, str):
                        parts.append(entry)
                    elif isinstance(entry, dict):
                        val = entry.get("_")
                        lab = entry.get("Label")
                        if val and lab:
                            parts.append(f"{lab}: {val}")
                        elif val:
                            parts.append(val)
            elif isinstance(texts, str):
                parts.append(texts)
            abstract = "\n".join([p for p in parts if p]).strip() or None
        elif isinstance(abstract_node, str):
            abstract = abstract_node.strip() or None

        authors: List[Dict[str, Any]] = []
        author_list = article.get("AuthorList", [])
        if isinstance(author_list, list):
            for author in author_list:
                if not isinstance(author, dict):
                    continue
                last = author.get("LastName")
                fore = author.get("ForeName")
                initials = author.get("Initials")
                collective = author.get("CollectiveName")
                full = collective if collective else ", ".join([p for p in [last, fore] if p])
                orcid = None
                identifiers = author.get("Identifier", [])
                if isinstance(identifiers, list):
                    for ident in identifiers:
                        if isinstance(ident, dict) and ident.get("Source", "").lower() == "orcid":
                            orcid = ident.get("_")
                            break
                authors.append(
                    {
                        "pmid": pmid,
                        "full_name": full or None,
                        "last_name": last,
                        "fore_name": fore,
                        "initials": initials,
                        "orcid": orcid,
                    }
                )

        # Publication types
        pub_type = None
        ptl = article.get("PublicationTypeList")
        if isinstance(ptl, list) and ptl:
            pub_type = ptl

        mesh = _extract_mesh(med.get("MeshHeadingList"), pmid)

        paper = {
            "pmid": pmid,
            "title": title,
            "journal": journal,
            "year": year,
            "doi": doi,
            "abstract": abstract,
            "pmcid": pmcid,
            "pub_type": pub_type,
        }
        return paper, authors, mesh

    if "BookDocument" in payload:
        doc = payload.get("BookDocument", {}) or {}
        pmid = str(doc.get("PMID", ""))

        title = doc.get("BookTitle") or doc.get("VernacularTitle")
        publisher = doc.get("Publisher", {})
        journal = (publisher.get("Name") if isinstance(publisher, dict) else None) or doc.get("CollectionTitle")
        year = parse_pubdate(doc.get("PubDate") or {})

        doi = None
        elocs = doc.get("ELocationID", [])
        if isinstance(elocs, list):
            for loc in elocs:
                if isinstance(loc, dict):
                    if loc.get("EIdType", "").lower() == "doi" and loc.get("_"):
                        doi = str(loc["_"]).strip()
                        break
                elif isinstance(loc, str):
                    loc_str = loc.strip()
                    if re.match(r'^10\.\d{4,}/', loc_str):
                        doi = loc_str
                        break

        # Fallback: check ArticleIdList in BookDocument
        book_id_list = doc.get("ArticleIdList", [])
        if not doi:
            if isinstance(book_id_list, list):
                for aid in book_id_list:
                    aid_str = str(aid).strip()
                    if re.match(r'^10\.\d{4,}/', aid_str):
                        doi = aid_str
                        break

        # Extract PMCID from ArticleIdList
        pmcid = None
        if isinstance(book_id_list, list):
            for aid in book_id_list:
                aid_str = str(aid).strip()
                if re.match(r'^PMC\d+$', aid_str):
                    pmcid = aid_str
                    break

        abstract = None
        abstract_node = doc.get("Abstract")
        if isinstance(abstract_node, dict):
            texts = abstract_node.get("AbstractText")
            parts: List[str] = []
            if isinstance(texts, list):
                for entry in texts:
                    if isinstance(entry, str):
                        parts.append(entry)
                    elif isinstance(entry, dict):
                        val = entry.get("_")
                        lab = entry.get("Label")
                        if val and lab:
                            parts.append(f"{lab}: {val}")
                        elif val:
                            parts.append(val)
            elif isinstance(texts, str):
                parts.append(texts)
            abstract = "\n".join([p for p in parts if p]).strip() or None
        elif isinstance(abstract_node, str):
            abstract = abstract_node.strip() or None

        authors: List[Dict[str, Any]] = []
        author_list = doc.get("AuthorList", [])
        if isinstance(author_list, list):
            for author in author_list:
                if not isinstance(author, dict):
                    continue
                last = author.get("LastName")
                fore = author.get("ForeName")
                initials = author.get("Initials")
                collective = author.get("CollectiveName")
                full = collective if collective else ", ".join([p for p in [last, fore] if p])
                orcid = None
                identifiers = author.get("Identifier", [])
                if isinstance(identifiers, list):
                    for ident in identifiers:
                        if isinstance(ident, dict) and ident.get("Source", "").lower() == "orcid":
                            orcid = ident.get("_")
                            break
                authors.append(
                    {
                        "pmid": pmid,
                        "full_name": full or None,
                        "last_name": last,
                        "fore_name": fore,
                        "initials": initials,
                        "orcid": orcid,
                    }
                )

        # Publication types
        pub_type = None
        ptl = doc.get("PublicationType")
        if isinstance(ptl, list) and ptl:
            pub_type = ptl

        mesh = _extract_mesh(doc.get("MeshHeadingList"), pmid)

        paper = {
            "pmid": pmid,
            "title": title,
            "journal": journal,
            "year": year,
            "doi": doi,
            "abstract": abstract,
            "pmcid": pmcid,
            "pub_type": pub_type,
        }
        return paper, authors, mesh

    return {"pmid": None, "title": None, "journal": None, "year": None, "doi": None, "abstract": None, "pmcid": None}, [], []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default=".env")
    ap.add_argument("--schema", default=os.getenv("PUBMED_SCHEMA","pubmed"))
    ap.add_argument("--pmids", default=None, help="Optional path to a file containing PMIDs (one per line)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--incremental", action="store_true", help="Only process records not yet in pubmed.papers")
    ap.add_argument("--force", action="store_true", help="Re-process all records (default if --pmids provided)")
    args = ap.parse_args()

    if args.env and os.path.exists(args.env): load_dotenv(args.env)
    else: load_dotenv()
    schema = args.schema

    # SQL templates - default to incremental mode (only new records)
    if args.pmids:
        # Specific PMIDs provided - process those
        SQL_SELECT_RAW = f"SELECT pmid, payload FROM ops.rawdata WHERE pmid = ANY(%s)"
    elif args.force:
        # Force re-process all records
        SQL_SELECT_RAW = f"SELECT pmid, payload FROM ops.rawdata ORDER BY pmid"
        if args.limit: SQL_SELECT_RAW += f" LIMIT {args.limit}"
    else:
        # Incremental mode (default): only process records NOT in pubmed.papers
        SQL_SELECT_RAW = f"""
            SELECT r.pmid, r.payload
            FROM ops.rawdata r
            LEFT JOIN {schema}.papers p ON r.pmid = p.pmid
            WHERE p.pmid IS NULL
            ORDER BY r.pmid
        """
        if args.limit: SQL_SELECT_RAW += f" LIMIT {args.limit}"

    SQL_UPSERT_PAPER = f"""
    INSERT INTO {schema}.papers (pmid, title, journal, year, doi, abstract, pmcid, pub_type)
    VALUES (%(pmid)s, %(title)s, %(journal)s, %(year)s, %(doi)s, %(abstract)s, %(pmcid)s, %(pub_type)s)
    ON CONFLICT (pmid) DO UPDATE
      SET title    = EXCLUDED.title,
          journal  = EXCLUDED.journal,
          year     = EXCLUDED.year,
          doi      = EXCLUDED.doi,
          abstract = EXCLUDED.abstract,
          pmcid    = COALESCE(EXCLUDED.pmcid, {schema}.papers.pmcid),
          pub_type = COALESCE(EXCLUDED.pub_type, {schema}.papers.pub_type);
    """

    SQL_DEL_MESH = f"DELETE FROM {schema}.mesh WHERE pmid = %(pmid)s;"
    SQL_INS_MESH = f"""
    INSERT INTO {schema}.mesh (pmid, descriptor, qualifier, is_major)
    VALUES (%(pmid)s, %(descriptor)s, %(qualifier)s, %(is_major)s);
    """

    # Authors dimension + junction
    SQL_UPSERT_AUTHOR = f"""
    INSERT INTO {schema}.authors (orcid, full_name, last_name, fore_name, initials, author_key, is_collective, updated_at)
    VALUES (%(orcid)s, %(full_name)s, %(last_name)s, %(fore_name)s, %(initials)s, %(author_key)s, %(is_collective)s, now())
    ON CONFLICT (author_key) DO UPDATE
      SET full_name  = COALESCE(EXCLUDED.full_name,  {schema}.authors.full_name),
          last_name  = COALESCE(EXCLUDED.last_name,  {schema}.authors.last_name),
          fore_name  = COALESCE(EXCLUDED.fore_name,  {schema}.authors.fore_name),
          initials   = COALESCE(EXCLUDED.initials,   {schema}.authors.initials),
          orcid      = COALESCE({schema}.authors.orcid, EXCLUDED.orcid),
          updated_at = now()
    RETURNING author_id;
    """
    SQL_DEL_AUTHORSHIPS = f"DELETE FROM {schema}.authorships WHERE pmid = %(pmid)s;"
    SQL_INS_AUTHORSHIP  = f"INSERT INTO {schema}.authorships (pmid, author_id, author_name) VALUES (%(pmid)s, %(author_id)s, %(author_name)s) ON CONFLICT DO NOTHING;"

    # Load target pmids if provided
    pmid_list = None
    if args.pmids:
        with open(args.pmids, "r", encoding="utf-8") as f:
            pmid_list = [ln.strip() for ln in f if ln.strip()]
        if args.limit:
            pmid_list = pmid_list[:args.limit]

    with get_pg() as conn, conn.cursor() as cur:
        # Show mode
        if args.pmids:
            mode = "specific PMIDs"
        elif args.force:
            mode = "force (all records)"
        else:
            mode = "incremental (new records only)"
        print(f"Mode: {mode}")

        if pmid_list is not None:
            cur.execute(SQL_SELECT_RAW, (pmid_list,))
        else:
            cur.execute(SQL_SELECT_RAW)
        rows = cur.fetchall()

        if len(rows) == 0:
            print("No new records to normalize.")
            return

        print(f"Normalizing {len(rows)} records...")

        processed = 0
        total = len(rows)
        for pmid, payload in rows:
            if isinstance(payload, str):
                try:
                    payload = json.loads(payload)
                except Exception:
                    print(f"WARN: pmid {pmid} payload not json-parsable; skipping")
                    continue

            paper, authors, mesh = parse_article(payload)
            if not paper.get("pmid"):
                print(f"SKIP: pmid {pmid} has no parseable PMID")
                continue

            # papers
            cur.execute(SQL_UPSERT_PAPER, paper)

            # mesh (replace per PMID)
            cur.execute(SQL_DEL_MESH, {"pmid": paper["pmid"]})
            mesh_ins = 0
            for m in mesh:
                cur.execute(SQL_INS_MESH, m)
                mesh_ins += 1

            # authors dimension + authorships (replace per PMID)
            cur.execute(SQL_DEL_AUTHORSHIPS, {"pmid": paper["pmid"]})
            seen_keys = set()
            author_ins = 0
            authorship_ins = 0
            for a in authors:
                key, is_coll, disp = author_key(a)
                if not key or key in seen_keys:
                    continue
                seen_keys.add(key)
                cur.execute(SQL_UPSERT_AUTHOR, {
                    "orcid": a.get("orcid"),
                    "full_name": a.get("full_name"),
                    "last_name": a.get("last_name"),
                    "fore_name": a.get("fore_name"),
                    "initials": a.get("initials"),
                    "author_key": key,
                    "is_collective": is_coll
                })
                author_id = cur.fetchone()[0]
                author_ins += 1
                cur.execute(SQL_INS_AUTHORSHIP, {
                    "pmid": paper["pmid"],
                    "author_id": author_id,
                    "author_name": disp,
                })
                authorship_ins += 1

            processed += 1
            # Progress every 500 records
            if processed % 500 == 0:
                print(f"Progress: {processed}/{total} records...")

        conn.commit()
    print(f"Normalization complete: {processed} records processed.")

if __name__ == "__main__":
    load_dotenv()  # noop if handled above
    main()
