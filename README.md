# SciAI App — Operator Guide

## Overview
The Streamlit app (`app.py`) orchestrates a production line:

**Acquisition → Ingest → Research**

---

## Dependencies
- Python 3.12+
- `pyproject.toml` (poetry/pip), `.env` (secrets), `config.toml` (runtime config)
- Weaviate ≥ 1.27.x + `weaviate-client` ≥ 4.17
- Postgres (see DSN in `.env`)
- Optional: `sentence-transformers` for embeddings

---

## Panels & Steps

### Acquisition
1. **Harvest PubMed**
   - **Scripts:** `step1_pmids.py`, `step2_fetch_raw.py`
   - **Inputs:** query string (UI textbox)
   - **Writes:** `01-pmids/`, `02-raw/`
   - **DB:** none
   - **Message contract:**  
     - `step1_pmids.py` must print a line starting with `HARVESTED_PMIDS=` followed by an integer.  
     - `step2_fetch_raw.py` must print `RAW_RECORDS_SAVED=` followed by an integer.

2. **Normalize Data**
   - **Script:** `step3_normalize_data.py`
   - **DB:** `pubmed.papers`, `pubmed.authors`, `pubmed.mesh`, `pubmed.authorships`
   - **Message contract:** prints single line:
     ```
     NORMALIZED papers=### authors=### authorships=### mesh=###
     ```

3. **Fetch Fulltexts**
   - **Scripts:** `step4_flag_pmc.py`, `step5_candidates.py`, `step6_fetch_full_texts.py`, `step7_classify_prepare.py`
   - **Agent (optional):** `agent.py` for remaining gaps
   - **DB/Tables:** `sciai.fulltext_candidates` + provenance tables
   - **Message contract:** each step prints a single stats line, e.g.:
     - `FLAGGED_PMC=###`
     - `CANDIDATES=###`
     - `FETCHED html=### pdf=### errors=###`
     - `CLASSIFIED landing=### fulltext_html=### fulltext_pdf=### scan_pdf=### paywall=###`
     - `AGENT_COMPLETED fixed=### remaining=###`

---

### Ingest
**Source:** files in `doc.files` + DB provenance.

Stages are executed via `process/runner.py` to keep logic centralized.

1. **Import files**  
   - **Script:** `import_files.py` → populates `doc.files` and metadata.  
   - **Message:** `IMPORTED files=###`

2. **Classify doc.files / register provenance**  
   - **Script:** `classify.py`  
   - **Message:** `DOCS_CLASSIFIED ok=### skipped=### errors=###`

3. **Chunking & Sectionizing**  
   - **runner:** `python process/runner.py --stage chunk`  
   - **Uses:** `process/pdf.py`, `process/html.py`, `process/chunker.py`, `process/sectionize.py`  
   - **Message:** `CHUNKS_PRODUCED total=### papers=###`

4. **Embedding**  
   - **runner:** `python process/runner.py --stage embed`  
   - **Uses:** `rag/llm.py` (if embedding helper lives there) or a dedicated embed module  
   - **Env:** `EMBED_MODEL_NAME`, `EMBEDDING_MODEL_DIM`  
   - **Message:** `EMBEDDINGS_PRODUCED total=### dim=###`

5. **Upload to Weaviate**  
   - **runner:** `python process/runner.py --stage upload`  
   - **Uses:** `store/weav.py` (Weaviate client), `schemas/`  
   - **Message:** `VECTORS_UPLOADED total=### class=PaperChunk`

> **Contract:** `runner.py` must accept `--stage {chunk|embed|upload}` and print a single stats line (above). The UI reads the whole stdout but highlights that line.

---

### Research
- **Script:** `ask.py`
- **Uses:** `rag/retriever.py`, `rag/pipeline.py`, `rag/prompts.py`, `rag/llm.py`
- **Config:** `config.prompts.json`
- **Message:** Free-form; the app simply displays stdout of `ask.py`.

---

## Configuration
- `.env`  
  - `PG_DSN=postgresql://user:pass@host:5432/db`  
  - `WEAVIATE_HOST=127.0.0.1`, `WEAVIATE_HTTP_PORT=8080`, `WEAVIATE_GRPC_PORT=50051`  
  - `WEAVIATE_API_KEY=...` (if set)
  - `EMBED_MODEL_NAME=pritamdeka/S-PubMedBert-MS-MARCO`  
  - `EMBEDDING_MODEL_DIM=768`
- `config.toml`  
  - folders: `01-pmids`, `02-raw`, `doc.files`, etc.  
  - concurrency: per-host caps, global workers, timeouts  
  - provenance switches

---

## Operational Rules
- **Idempotency:** stable UUIDs for chunks (`uuid5(paper_id:chunk_id)`), re-runs overwrite.  
- **Resume:** every step persists progress; re-running processes only items with `state IN ('queued','unknown','landing') AND attempts < N`.  
- **I/O:** content-addressed file store (`sha256/aa/bb/<hash>.pdf`), atomic writes (`os.replace`).  
- **Closing connections:** weaviate client must call `client.close()`; DB cursors auto-close.

---

## Troubleshooting Cheats
- **Embedding dim mismatch:** set `EMBEDDING_MODEL_DIM` to the model’s true dim.  
- **Vectors not in Weaviate:** check class name & dimension, then confirm UUID stability.  
- **Long fulltext runs:** cap per-host concurrency (2–3), global 12–16, timeouts 45s.  
- **Version mismatch:** `weaviate-client 4.17 ↔ server ≥ 1.27.x`.

