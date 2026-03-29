#!/usr/bin/env python3
"""
ingestion/runner.py — SciAI production-line stages

Stages:
  chunk  -> read doc.files, chunk text, write ops.chunks
  embed  -> read chunks lacking embeddings, produce vectors, write ops.chunk_embeddings
  upload -> read embeddings not yet in Weaviate, upsert to class, mark synced

CLI contract (one line near the end):
  CHUNKS_PRODUCED total=### papers=### garbage_rejected=###
  EMBEDDINGS_PRODUCED total=### dim=###
  VECTORS_UPLOADED total=### class=PaperChunk
"""

from __future__ import annotations
import logging
import warnings
from _infra.config import load_settings
import os
import sys
import time
import argparse

logger = logging.getLogger(__name__)
from dataclasses import dataclass, field
from typing import List, Dict, Tuple

# Set PyTorch CUDA memory allocator config to avoid fragmentation
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

# Suppress SWIG warnings from Weaviate client (Python 3.12+ strictness)
warnings.filterwarnings("ignore", category=UserWarning, message=".*SwigPy.*")
warnings.filterwarnings("ignore", category=UserWarning, message=".*swigvarlink.*")

# Fix PyTorch CUDA allocator deprecation warning
if 'PYTORCH_CUDA_ALLOC_CONF' in os.environ:
    os.environ['PYTORCH_ALLOC_CONF'] = os.environ['PYTORCH_CUDA_ALLOC_CONF']

# environment loader
from pathlib import Path
from dotenv import load_dotenv, find_dotenv

# --- local modules (UPDATED: ingestion instead of process) ---
from store import db as dbh                      # connect(), insert_chunks(), insert_embeddings(), select_*(), mark_synced()
from store import weav as weav_store    # connect(), ensure_schema(), insert_many(), stable_uuid()
from ingestion import pdf as pdfmod              # extract_sections(path) -> List[Dict]
from ingestion import html_extractor as htmlmod  # extract_sections(path) -> List[Dict]
from ingestion import chunker                    # make_chunks(sections) -> List[Dict]

settings = load_settings()


# ===================== Garbage Detection =====================

def is_valid_chunk(text: str) -> Tuple[bool, str]:
    """
    Validate chunk text quality.
    Returns (is_valid, rejection_reason).
    """
    if not text or not text.strip():
        return False, "empty"
    
    text = text.strip()
    
    # Too short
    if len(text) < 100:
        return False, "too_short"
    
    # Unicode replacement characters (garbage from bad PDF extraction)
    replacement_count = text.count('\ufffd')
    if replacement_count > len(text) * 0.05:  # >5% replacement chars
        return False, "unicode_replacement"
    
    # High ratio of special/non-printable characters
    special_count = sum(1 for c in text if not c.isprintable() and c not in '\n\t ')
    if special_count > len(text) * 0.10:  # >10% special chars
        return False, "high_special_char"
    
    # Section header only (no real content)
    if len(text) < 200 and text.isupper():
        return False, "section_header"
    
    # Numeric garbage
    alpha_count = sum(1 for c in text if c.isalpha())
    if alpha_count < len(text) * 0.30:  # <30% letters
        return False, "numeric_only"
    
    return True, "ok"


def sanitize_text(text: str) -> str:
    """Clean text for database insertion."""
    if not text:
        return ""
    # Remove NUL bytes
    text = text.replace('\x00', '')
    # Remove other control characters except newline/tab
    text = ''.join(c if c.isprintable() or c in '\n\t' else ' ' for c in text)
    # Normalize whitespace
    import re
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


# ===================== Embedder =====================

def get_embedder(model_name: str, normalize: bool = True):
    """
    Return an embedder with .encode(list[str]) -> List[List[float]] (JSON-safe floats).
    - Auto-picks GPU if torch + CUDA available.
    - normalize=True applies L2 normalization in SentenceTransformers.
    """
    try:
        from sentence_transformers import SentenceTransformer
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = SentenceTransformer(model_name, device=device)
        model.max_seq_length = 512
        logger.info("Embedding model max_seq_length set to 512")

        def _encode(texts: List[str]) -> List[List[float]]:
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except:
                pass

            vecs = model.encode(
                texts,
                convert_to_tensor=False,
                normalize_embeddings=normalize,
                batch_size=int(os.getenv("EMBED_BATCH", "32")),
                show_progress_bar=False,
            )
            return [[float(x) for x in v] for v in vecs]
        
        class _Embedder:
            def encode(self, ts: List[str]) -> List[List[float]]:
                return _encode(ts)
        return _Embedder()
    except Exception as e:
        if os.getenv("ALLOW_STUB_EMBEDDER") == "1":
            logger.warning("ALLOW_STUB_EMBEDDER=1: using deterministic stub embedder (TESTING ONLY)")
            dim = int(os.getenv("EMBEDDING_MODEL_DIM", "768"))
            def stub(texts: List[str]) -> List[List[float]]:
                out = []
                for t in texts:
                    v = [0.0] * dim
                    h = abs(hash(t)) % (10**9)
                    v[0] = (h % 97) / 97.0
                    v[dim//2] = (h % 193) / 193.0
                    v[-1] = (h % 389) / 389.0
                    out.append(v)
                return out
            class _Stub:
                def encode(self, ts: List[str]) -> List[List[float]]:
                    return stub(ts)
            return _Stub()
        logger.error("Failed to load embedding model '%s': %s", model_name, e)
        raise RuntimeError(
            f"Embedding model '{model_name}' failed to load: {e}. "
            f"Set ALLOW_STUB_EMBEDDER=1 to use a deterministic stub for testing."
        ) from e


# ===================== Metrics =====================

@dataclass
class Metrics:
    papers: int = 0
    chunks: int = 0
    embeds: int = 0
    dim: int = 0
    uploaded: int = 0
    garbage_rejected: int = 0
    rejection_reasons: Dict[str, int] = field(default_factory=dict)


# ===================== Helpers =====================

def _is_pdf(path: str) -> bool:
    if not path:
        return False
    return path.lower().endswith(".pdf")

def _extract_sections(path: str) -> List[Dict]:
    """Return list of {text, ...} from PDF or HTML."""
    if not path:
        raise ValueError("Path is None or empty")
    return pdfmod.extract_sections(path) if _is_pdf(path) else htmlmod.extract_sections(path)

def _chunk_sections(sections: List[Dict]) -> List[Dict]:
    """Return list of {text, section_id?, token_len?, order?}."""
    return chunker.make_chunks(sections)


# ===================== Stage: chunk =====================

def select_files_needing_chunks(conn, limit: int) -> List[Tuple[int, str]]:
    """
    Select files that need chunking from docs.files - the canonical source.
    Excludes files marked as unchunkable or with errors.
    """
    with conn.cursor() as cur:
        cur.execute("""
            SELECT f.paper_id::bigint, f.path
            FROM docs.files f
            WHERE f.path IS NOT NULL
              AND f.bytes > 15000
              AND (f.status IS NULL OR f.status NOT IN ('unchunkable', 'error_read', 'error_extract', 'misnamed_pdf', 'landing_page_pending'))
              AND NOT EXISTS (
                  SELECT 1 FROM ops.chunks c WHERE c.paper_id = f.paper_id::bigint
              )
            ORDER BY f.paper_id::bigint
            LIMIT %s
        """, (limit,))
        return cur.fetchall()


def mark_file_unchunkable(conn, paper_id: int, reason: str = 'unchunkable') -> None:
    """Mark a file as unchunkable so it won't be retried."""
    with conn.cursor() as cur:
        cur.execute("""
            UPDATE docs.files 
            SET status = %s 
            WHERE paper_id = %s
        """, (reason, paper_id))


def stage_chunk(cfg) -> Metrics:
    """
    Input  : docs.files (paths) for papers NOT YET in ops.chunks
    Output : ops.chunks (with garbage filtering)
    
    Files that produce 0 valid chunks are marked as 'unchunkable' to avoid retry.
    """
    m = Metrics()
    limit = int(os.getenv("CHUNK_LIMIT", str(cfg.get("chunk_limit", 1_000_000))))

    with dbh.connect() as conn:
        rows = select_files_needing_chunks(conn, limit)
        
        if not rows:
            print(f"CHUNKS_PRODUCED total=0 papers=0 garbage_rejected=0")
            return m

        print(f"[chunk] Found {len(rows)} papers needing chunks")

        for paper_id, path in rows:
            m.papers += 1
            
            try:
                sections = _extract_sections(path)
                
                if not sections:
                    print(f"No text extracted from: {path[:80]}")
                    mark_file_unchunkable(conn, paper_id, 'unchunkable')
                    conn.commit()
                    continue
                
                raw_chunks = _chunk_sections(sections)
                
                # Filter garbage chunks
                valid_chunks = []
                for chunk in raw_chunks:
                    text = chunk.get('text', '')
                    is_valid, reason = is_valid_chunk(text)
                    
                    if is_valid:
                        chunk['text'] = sanitize_text(text)
                        valid_chunks.append(chunk)
                    else:
                        m.garbage_rejected += 1
                        m.rejection_reasons[reason] = m.rejection_reasons.get(reason, 0) + 1
                
                if not valid_chunks:
                    print(f"[WARN] paper_id={paper_id}: 0 valid chunks from {len(raw_chunks)} total (all garbage)")
                    mark_file_unchunkable(conn, paper_id, 'unchunkable')
                    conn.commit()
                    continue
                
                # Insert valid chunks
                dbh.insert_chunks(conn, paper_id, valid_chunks)
                conn.commit()
                m.chunks += len(valid_chunks)
                
            except Exception as e:
                print(f"[chunk] ERROR paper_id={paper_id}: {e}")
                mark_file_unchunkable(conn, paper_id, 'error_extract')
                conn.commit()

        # Summary
        if m.rejection_reasons:
            print(f"[chunk] Rejection breakdown: {m.rejection_reasons}")
        
        print(f"CHUNKS_PRODUCED total={m.chunks} papers={m.papers} garbage_rejected={m.garbage_rejected}")
        return m


# ===================== Stage: embed =====================

def stage_embed(cfg) -> Metrics:
    """
    Input  : ops.chunks (text) where chunk_id NOT IN ops.chunk_embeddings
    Output : ops.chunk_embeddings (jsonb vector)
    """
    m = Metrics()
    batch = int(os.getenv("EMBED_BATCH", str(cfg.get("embed_batch", 32))))
    limit = int(os.getenv("EMBED_LIMIT", str(cfg.get("embed_limit", 20_000))))
    model_name = os.getenv("EMBED_MODEL_NAME", cfg.get("embed_model", "pritamdeka/S-PubMedBert-MS-MARCO"))
    m.dim = int(os.getenv("EMBEDDING_MODEL_DIM", str(cfg.get("embed_dim", 768))))

    embedder = get_embedder(model_name=model_name, normalize=True)

    with dbh.connect() as conn:
        rows = dbh.select_chunks_missing_embeddings(conn, limit)
        if not rows:
            print(f"EMBEDDINGS_PRODUCED total=0 dim={m.dim}")
            return m

        buf: List[Tuple[int,int,str]] = []
        for (paper_id, chunk_id, text) in rows:
            buf.append((int(paper_id), int(chunk_id), text))
            if len(buf) >= batch:
                _flush_embeddings(conn, buf, embedder)
                m.embeds += len(buf)
                buf.clear()
        
        if buf:
            _flush_embeddings(conn, buf, embedder)
            m.embeds += len(buf)

    print(f"EMBEDDINGS_PRODUCED total={m.embeds} dim={m.dim}")
    return m

def _flush_embeddings(conn, items: List[Tuple[int,int,str]], embedder) -> None:
    import gc
    texts = [t for _, _, t in items]
    vecs = embedder.encode(texts)
    dbh.insert_embeddings(conn, items, vecs)
    conn.commit()

    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
    except:
        pass


# ===================== Stage: upload =====================

def stage_upload(cfg) -> Metrics:
    """
    Input  : ops.chunks + ops.chunk_embeddings, where chunks.weav_synced IS NOT TRUE
    Output : Weaviate objects upserted; chunks marked synced
    """
    m = Metrics()
    cls = os.getenv("WEAVIATE_CLASS_SCIAI_FULLTEXT", cfg.get("weav_class", "ClSciAI_Fulltext"))
    limit = int(os.getenv("UPLOAD_LIMIT", str(cfg.get("upload_limit", 20_000))))
    batch = int(os.getenv("UPLOAD_BATCH", str(cfg.get("upload_batch", 512))))

    client = weav_store.connect()
    weav_store.ensure_schema(client, cls)
    col = client.collections.get(cls)

    try:
        with dbh.connect() as conn:
            rows = dbh.select_for_upload(conn, limit)
            if not rows:
                print(f"VECTORS_UPLOADED total=0 class={cls}")
                return m

            buf = []
            failed_chunks = []
            
            for (paper_id, chunk_id, text, pmid, vector) in rows:
                if vector is None or len(vector) == 0:
                    print(f"[WARN] Skipping chunk {chunk_id}: empty vector", file=sys.stderr)
                    failed_chunks.append((paper_id, chunk_id, "empty_vector"))
                    continue
                
                if len(vector) != 768:
                    print(f"[WARN] Skipping chunk {chunk_id}: wrong dimension {len(vector)}", file=sys.stderr)
                    failed_chunks.append((paper_id, chunk_id, f"wrong_dim_{len(vector)}"))
                    continue
                
                props = {
                    "paper_id": int(paper_id),
                    "chunk_id": int(chunk_id),
                    "pmid": pmid or "",
                    "text": text,
                }
                
                buf.append({
                    "uuid": weav_store.stable_uuid(props["paper_id"], props["chunk_id"]),
                    "properties": props,
                    "vector": vector,
                })
                
                if len(buf) >= batch:
                    success, errors = _upload_batch_safe(col, buf, conn)
                    m.uploaded += success
                    failed_chunks.extend(errors)
                    buf.clear()
            
            if buf:
                success, errors = _upload_batch_safe(col, buf, conn)
                m.uploaded += success
                failed_chunks.extend(errors)

            if failed_chunks:
                print(f"[WARN] Failed to upload {len(failed_chunks)} chunks", file=sys.stderr)
                for paper_id, chunk_id, reason in failed_chunks[:10]:
                    print(f"  - chunk {chunk_id} (paper {paper_id}): {reason}", file=sys.stderr)

        print(f"VECTORS_UPLOADED total={m.uploaded} class={cls}")
        return m
    finally:
        client.close()


def _upload_batch_safe(col, buf, conn):
    """
    Upload batch with error handling and verification.
    Returns: (success_count, [(paper_id, chunk_id, error_msg), ...])
    """
    if not buf:
        return (0, [])
    
    try:
        weav_store.insert_many(col, buf)
        
        # Verify first item
        first_uuid = buf[0]["uuid"]
        try:
            verification = col.query.fetch_object_by_id(first_uuid, include_vector=True)
            if verification and verification.vector:
                vec_len = len(verification.vector.get('default', [])) if isinstance(verification.vector, dict) else len(verification.vector)
                if vec_len == 0:
                    print(f"[ERROR] Batch upload succeeded but vectors NOT stored!", file=sys.stderr)
                    return (0, [(b["properties"]["paper_id"], b["properties"]["chunk_id"], "vector_not_stored") for b in buf])
            else:
                print(f"[ERROR] Batch upload succeeded but object not found!", file=sys.stderr)
                return (0, [(b["properties"]["paper_id"], b["properties"]["chunk_id"], "object_not_found") for b in buf])
        except Exception as e:
            print(f"[WARN] Could not verify upload: {e}", file=sys.stderr)
        
        dbh.mark_synced(conn, [(b["properties"]["paper_id"], b["properties"]["chunk_id"]) for b in buf])
        conn.commit()
        
        return (len(buf), [])
        
    except Exception as e:
        print(f"[ERROR] Batch upload failed: {e}", file=sys.stderr)
        conn.rollback()
        
        # Try individual uploads
        success = 0
        failures = []
        
        for item in buf:
            try:
                col.data.insert(
                    properties=item["properties"],
                    vector=item["vector"],
                    uuid=item["uuid"]
                )
                dbh.mark_synced(conn, [(item["properties"]["paper_id"], item["properties"]["chunk_id"])])
                conn.commit()
                success += 1
            except Exception as e2:
                failures.append((item["properties"]["paper_id"], item["properties"]["chunk_id"], str(e2)[:100]))
                conn.rollback()
        
        return (success, failures)


# ===================== CLI =====================

def load_config():
    cfg = {
        "chunk_limit": 1_000_000,
        "embed_batch": 32,
        "embed_limit": 20_000,
        "embed_model": os.getenv("EMBED_MODEL_NAME", "pritamdeka/S-PubMedBert-MS-MARCO"),
        "embed_dim": int(os.getenv("EMBEDDING_MODEL_DIM", "768")),
        "upload_limit": 20_000,
        "upload_batch": 512,
        "weav_class": os.getenv("WEAVIATE_CLASS_SCIAI", "ClSciAI_Fulltext"),
    }
    return cfg

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["chunk", "embed", "upload"], required=True)
    ap.add_argument("--embed-limit", type=int, help="Override embed limit for this run")
    ap.add_argument("--embed-batch", type=int, help="Override embed batch size for this run")
    ap.add_argument("--upload-limit", type=int, help="Override upload limit for this run")
    ap.add_argument("--upload-batch", type=int, help="Override upload batch size for this run")
    args = ap.parse_args()

    cfg = load_config()
    if args.embed_limit is not None:
        cfg["embed_limit"] = args.embed_limit
    if args.embed_batch is not None:
        cfg["embed_batch"] = args.embed_batch
    if args.upload_limit is not None:
        cfg["upload_limit"] = args.upload_limit
    if args.upload_batch is not None:
        cfg["upload_batch"] = args.upload_batch
    t0 = time.time()

    if args.stage == "chunk":
        stage_chunk(cfg)
    elif args.stage == "embed":
        stage_embed(cfg)
    elif args.stage == "upload":
        stage_upload(cfg)

    dt = time.time() - t0
    print(f"[done] stage={args.stage} elapsed={dt:.1f}s", file=sys.stderr)


if __name__ == "__main__":
    main()