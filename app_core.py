from pathlib import Path
from dotenv import load_dotenv
import os
import sys
import subprocess
import json
import datetime as dt
import textwrap
import streamlit as st

from _infra.config import load_settings

# Frontend mode detection - set by app_research.py or app_datamgmt.py
# "research" = Research, Bibliometrics, Cluster Map, MeSH Analysis
# "datamgmt" = Acquisition, Ingest, Metadata, Statistics, Websites, Uploads
# None = all panels (legacy mode, same as original app.py)
FRONTEND_MODE = os.environ.get("SCIAI_FRONTEND", None)

settings = load_settings()
LIB_ROOT = Path(__file__).resolve().parent
APP_ROOT = Path(__file__).resolve().parent
load_dotenv(APP_ROOT / ".env")  # apps/sciai/.env
load_dotenv(APP_ROOT / "_infra" / ".env")  # API keys from infra

REPO_ROOT = APP_ROOT.parents[1]
PYTHON_BIN = os.environ.get("PYTHON_BIN", sys.executable)
HARVEST_ROOT = Path(
    os.getenv(
        "HARVEST_ROOT",
        str(settings.paths.data_root / "harvest"),
    )
)
DEFAULT_QUERY_FILE = APP_ROOT / "acquisition/pubmed/default_query.txt"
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

BASE_ENV = os.environ.copy()
existing_py_path = BASE_ENV.get("PYTHONPATH")
base_py_path = str(LIB_ROOT)
if existing_py_path:
    BASE_ENV["PYTHONPATH"] = f"{base_py_path}:{existing_py_path}"
else:
    BASE_ENV["PYTHONPATH"] = base_py_path


# ---------- Helpers ----------
def load_default_pmid_query() -> str:
    """Load persisted default PubMed query for the acquisition flow."""
    if DEFAULT_QUERY_FILE.exists():
        data = DEFAULT_QUERY_FILE.read_text(encoding="utf-8").strip()
        if data:
            return data
    return DEFAULT_QUERY_FALLBACK


def save_default_pmid_query(value: str) -> None:
    """Persist the default PubMed query so CLI and UI stay in sync."""
    DEFAULT_QUERY_FILE.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_QUERY_FILE.write_text((value or "").strip() + "\n", encoding="utf-8")


def run(cmd: list[str] | str, *, cwd: Path | None = None, env: dict | None = None):
    """Run a shell command, return (rc, out)."""
    if isinstance(cmd, str):
        shell_cmd = ["bash", "-lc", cmd]
    else:
        shell_cmd = cmd
    run_env = BASE_ENV.copy()
    if env:
        run_env.update(env)
    workdir = cwd if cwd is not None else APP_ROOT
    p = subprocess.run(
        shell_cmd,
        check=False,
        capture_output=True,
        text=True,
        cwd=str(workdir),
        env=run_env,
    )
    out = (p.stdout or "") + (("\n" + p.stderr) if p.stderr else "")
    return p.returncode, out.strip()

def status(ok: bool, title: str, details: str = ""):
    border = "#16a34a" if ok else "#ef4444"
    st.markdown(
        f"<div style='border-left:6px solid {border}; padding:.6rem .9rem; "
        f"border-radius:.25rem; background:#0b0f19'>{title}</div>",
        unsafe_allow_html=True,
    )
    if details:
        st.code(details)


def format_research_output(
    query: str,
    answer: str,
    sources: list,
    chunks: list,
    k: int,
    max_tokens: int,
    model: str,
    collection: str = "ClSciAI_Fulltext",
    search_config: dict = None,
    temperature: float = None,
    max_ctx: int = None,
    provider: str = None,
) -> str:
    """Format research results into markdown for saving/copying (v0.91)."""
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = [
        "# PD-AI Research Output",
        f"**Generated**: {now}",
        "",
        "---",
        "",
        "## Query",
        query,
        "",
        "---",
        "",
        "## Parameters",
        "| Parameter | Value |",
        "|-----------|-------|",
        f"| Papers (K) | {k} |",
        f"| Max response tokens | {max_tokens} |",
        f"| LLM Provider | {provider or 'N/A'} |",
        f"| LLM Model | {model} |",
    ]

    # Add temperature if provided
    if temperature is not None:
        lines.append(f"| Temperature | {temperature} |")

    # Add max_ctx if provided
    if max_ctx is not None:
        lines.append(f"| Max context (chars) | {max_ctx:,} |")

    lines.append(f"| Collection(s) | {collection} |")

    # Add search config details if available
    if search_config:
        if search_config.get('min_similarity', 0) > 0:
            lines.append(f"| Min Similarity | {search_config['min_similarity']} |")
        if search_config.get('cross_bonus', 0) > 0:
            lines.append(f"| Cross-collection bonus | {search_config['cross_bonus']} |")
        if not search_config.get('auto_route', True):
            sources_used = []
            if search_config.get('use_sql'): sources_used.append('SQL')
            if search_config.get('use_fulltext'): sources_used.append('Fulltext')
            if search_config.get('use_metadata'): sources_used.append('Metadata')
            if search_config.get('use_misc'): sources_used.append('Misc')
            lines.append(f"| Manual Sources | {', '.join(sources_used)} |")

    lines.extend([
        "",
        "---",
        "",
        "## Response",
        answer,
        "",
        "---",
        "",
        "## Chunks Retrieved",
        "| # | PMID | Similarity | Source | Excerpt |",
        "|---|------|------------|--------|---------|",
    ])

    # Add chunk details
    for i, chunk in enumerate(chunks[:30], 1):  # Increased to 30 chunks
        if isinstance(chunk, dict):
            pmid = chunk.get('pmid', 'N/A')
            sim = chunk.get('similarity', chunk.get('score', 'N/A'))
            if isinstance(sim, float):
                sim = f"{sim:.3f}"
            source = chunk.get('source_collection', 'N/A')
            text = chunk.get('text', chunk.get('content', ''))[:80].replace('\n', ' ').replace('|', '\\|')
            lines.append(f"| {i} | {pmid} | {sim} | {source} | \"{text}...\" |")

    lines.extend([
        "",
        "---",
        "",
        "## Bibliography",
    ])

    # Add bibliography from sources with clickable PubMed links
    for i, src in enumerate(sources, 1):
        if isinstance(src, dict):
            pmid = src.get('pmid', 'Unknown')
            title = src.get('title', 'Unknown title')
            citation = src.get('citation', '')
            pubmed_url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"

            if citation:
                lines.append(f"{i}. {citation} — [PubMed]({pubmed_url})")
            else:
                lines.append(f"{i}. **PMID {pmid}**: {title} — [PubMed]({pubmed_url})")

    # Collect all unique PMIDs from chunks
    all_pmids = []
    for chunk in chunks:
        if isinstance(chunk, dict):
            pmid = chunk.get('pmid')
            if pmid and str(pmid) not in all_pmids:
                all_pmids.append(str(pmid))

    lines.extend([
        "",
        "---",
        "",
        "## All Papers Referenced",
    ])

    # Add all PMIDs with clickable links
    if all_pmids:
        for pmid in all_pmids:
            lines.append(f"- [{pmid}](https://pubmed.ncbi.nlm.nih.gov/{pmid}/)")
    else:
        lines.append("None")

    # Add MeSH enhancement info if available
    if search_config and search_config.get('mesh_enabled'):
        lines.extend([
            "",
            "---",
            "",
            "## MeSH Enhancement",
            f"- Papers analyzed: {search_config.get('mesh_top_n', 20)}",
            f"- Score weight (α): {search_config.get('mesh_alpha', 0.1)}",
            f"- Min shared terms: {search_config.get('mesh_min_shared', 3)}",
        ])

        # Add MeSH connections for chunks that have them
        mesh_enhanced = [c for c in chunks if c.get('mesh_connections')]
        if mesh_enhanced:
            lines.append(f"- Papers with MeSH connections: {len(mesh_enhanced)}")

    return "\n".join(lines)


def save_research_output(content: str) -> Path:
    """Save research output to sciai-showroom   folder."""
    library_dir = Path(os.getenv("SCIAI_SHOWROOM_DIR", "/ai/johanneskeizer.com/content/sciai-showroom"))
    library_dir.mkdir(parents=True, exist_ok=True)

    timestamp = dt.datetime.now().strftime("%Y-%m-%d-%H%M%S")
    filename = f"PD-AI-{timestamp}.md"
    filepath = library_dir / filename
    filepath.write_text(content, encoding="utf-8")
    return filepath


st.set_page_config(page_title="SciAI", layout="wide")


with st.sidebar.expander("Shortcuts"):

    def env_note():
        st.caption("Uses .env and config.toml in repo root; run `streamlit run app.py` from project root.")
        st.write("• `.env`  • `config.toml`  • `pyproject.toml`")

    env_note()


# ---------- Sidebar (Frontend-Aware) ----------
if FRONTEND_MODE == "research":
    st.sidebar.title("Research")
    st.sidebar.caption("LLM-powered research tools")

    # Research frontend panels
    category = st.sidebar.radio(
        "category",
        ["🔬 Research", "📊 Bibliometrics", "Cluster Map", "MeSH Analysis"],
        key="menu_category_research",
        label_visibility="collapsed"
    )

    if category == "Cluster Map":
        panel = "Cluster Map"
    elif category == "MeSH Analysis":
        panel = "MeSH Analysis"
    elif category == "📊 Bibliometrics":
        panel = "Bibliometrics"
    else:  # Research
        panel = "Research"
        if st.session_state.get("paper_results") or st.session_state.get("last_answer"):
            if st.sidebar.button("🔄 New Research", use_container_width=True):
                st.session_state["research_mode"] = None
                st.session_state["paper_results"] = []
                st.session_state["search_result"] = {}
                st.session_state["mesh_expansion"] = []
                st.session_state["mesh_matrix"] = {}
                st.session_state["last_answer"] = None
                st.session_state["last_output_mode"] = None
                st.session_state["ctx"] = ""
                st.session_state["sources"] = []
                st.session_state["question_box"] = ""
                st.session_state["last_selected_prompt"] = "-- New question --"
                st.session_state["selected_pmids"] = []
                st.rerun()

elif FRONTEND_MODE == "datamgmt":
    st.sidebar.title("Data Management")
    st.sidebar.caption("Acquisition & transformation")

    # Data management frontend panels
    category = st.sidebar.radio(
        "category",
        ["📚 PubMed", "🌐 Other Sources"],
        key="menu_category_datamgmt",
        label_visibility="collapsed"
    )

    if category == "📚 PubMed":
        st.sidebar.caption("PubMed Pipeline")
        panel = st.sidebar.radio(
            "submenu",
            ["Acquisition", "Ingest", "Metadata", "Statistics"],
            key="menu_panel_pubmed",
            label_visibility="collapsed"
        )
    else:  # Other Sources
        st.sidebar.caption("External Content")
        panel = st.sidebar.radio(
            "submenu",
            ["Websites", "Uploads"],
            key="menu_panel_sources",
            label_visibility="collapsed"
        )

else:
    # Legacy mode - all panels (original behavior)
    st.sidebar.title("Menu")

    if "menu_category" not in st.session_state:
        st.session_state["menu_category"] = "📚 PubMed"

    category = st.sidebar.radio(
        "category",
        ["📚 PubMed", "🌐 Other Sources", "🔬 Research", "📊 Bibliometrics", "Cluster Map", "MeSH Analysis"],
        key="menu_category",
        label_visibility="collapsed"
    )

    if category == "📚 PubMed":
        st.sidebar.caption("PubMed Pipeline")
        panel = st.sidebar.radio(
            "submenu",
            ["Acquisition", "Ingest", "Metadata", "Statistics"],
            key="menu_panel_pubmed",
            label_visibility="collapsed"
        )
    elif category == "🌐 Other Sources":
        st.sidebar.caption("External Content")
        panel = st.sidebar.radio(
            "submenu",
            ["Websites", "Uploads"],
            key="menu_panel_sources",
            label_visibility="collapsed"
        )
    elif category == "Cluster Map":
        st.sidebar.caption("Clustering Visualization")
        panel = "Cluster Map"
    elif category == "MeSH Analysis":
        st.sidebar.caption("analysis of MeSH Descriptors")
        panel = "MeSH Analysis"
    elif category == "📊 Bibliometrics":
        st.sidebar.caption("Publication Analytics (no LLM)")
        panel = "Bibliometrics"
    else:  # Research
        panel = "Research"
        if st.session_state.get("paper_results") or st.session_state.get("last_answer"):
            if st.sidebar.button("🔄 New Research", use_container_width=True):
                st.session_state["research_mode"] = None
                st.session_state["paper_results"] = []
                st.session_state["search_result"] = {}
                st.session_state["mesh_expansion"] = []
                st.session_state["mesh_matrix"] = {}
                st.session_state["last_answer"] = None
                st.session_state["last_output_mode"] = None
                st.session_state["ctx"] = ""
                st.session_state["sources"] = []
                st.session_state["question_box"] = ""
                st.session_state["last_selected_prompt"] = "-- New question --"
                st.session_state["selected_pmids"] = []
                st.rerun()

st.sidebar.divider()



# ---------- Acquisition ----------
if panel == "Acquisition":
    st.header("Acquisition")
    with st.expander("Harvest PubMed", expanded=True):
        default_query = load_default_pmid_query()
        q = st.text_area(
            "Query",
            value=default_query,
            height=120,
            placeholder='(Parkinson OR "Parkinson\'s Disease") AND (alpha-synuclein OR "Lewy Body")',
            key="pmid_query",
        )
        if st.button("Save query as default", use_container_width=False):
            save_default_pmid_query(q)
            st.success("Default query saved.")
        pmid_dir = HARVEST_ROOT / "pmids"
        pmid_files = []
        if pmid_dir.exists():
            pmid_files = sorted([p.name for p in pmid_dir.glob("*.txt")], reverse=True)

        c1, c2 = st.columns([1,1])
        with c1:
            if st.button("Step 1: Harvest PMIDs", use_container_width=True):
                cmd = [PYTHON_BIN, str(APP_ROOT / "acquisition/pubmed/pmids.py")]
                if q.strip():
                    cmd.extend(["--query", q.strip()])
                cmd.extend(["--outdir", str(pmid_dir)])
                rc, out = run(cmd)
                status(rc==0, "PMIDs harvested", out)

        with c2:
            selected_file = st.selectbox(
                "PMID file",
                pmid_files,
                index=0 if pmid_files else None,
                placeholder="(run step 1 first)",
                key="pmid_file_select",
            )
            if st.button("Step 2: Fetch raw metadata", use_container_width=True):
                if not selected_file:
                    status(False, "No PMID file available", f"Run step 1 first or drop files into {pmid_dir}")
                else:
                    pmid_path = pmid_dir / selected_file
                    rc, out = run([
                        PYTHON_BIN,
                        str(APP_ROOT / "acquisition/pubmed/fetch_raw.py"),
                        "--pmids",
                        str(pmid_path),
                    ])
                    status(rc==0, f"Raw metadata fetched ({selected_file})", out)

        st.caption("Writes: `/ai/data/harvest/pmids/` and `/ai/data/harvest/raw/`. Depends on `.env`, `config.toml`, `pyproject.toml`.")

    st.divider()
    with st.expander("Normalize Data", expanded=True):
        if st.button("Step 3: Normalize into DB", use_container_width=True):
            rc, out = run([PYTHON_BIN, str(APP_ROOT / "acquisition/pubmed/normalize.py")])
            status(rc==0, "Normalized to pubmed.* tables", out)
        st.caption("Incremental: only processes NEW records not yet in pubmed.papers.")

    st.divider()
    with st.expander("Fetch Fulltexts", expanded=True):
        col_mode, col_limit = st.columns(2)
        with col_mode:
            ft_mode = st.radio(
                "Mode",
                ["new", "retry"],
                horizontal=True,
                help="**new**: papers with no entry in ops.fulltexts | **retry**: papers without successful fulltext (pdf/html)"
            )
        with col_limit:
            ft_limit = st.number_input("Limit", min_value=0, value=1000,
                                       help="Max papers to process (0 = unlimited)")

        if st.button("Acquire Fulltexts", use_container_width=True):
            args = [PYTHON_BIN, str(APP_ROOT / "acquisition/pubmed/acquire_fulltext.py")]
            args.extend(["--mode", ft_mode])
            if ft_limit > 0:
                args.extend(["--limit", str(int(ft_limit))])
            rc, out = run(args)
            status(rc==0, f"Fulltext acquisition complete (mode={ft_mode})", out)

        st.caption("Unified fulltext acquisition using PMC, Unpaywall, OpenAlex, arXiv, bioRxiv, and publisher patterns. Targets ≥75% coverage.")

# ---------- Ingest ----------
elif panel == "Ingest":
    st.header("Ingest")

    with st.expander("Import fulltext → doc.files", expanded=True):
        if st.button("Import files", use_container_width=True):
            rc, out = run([PYTHON_BIN, str("ingestion/import_files.py")])
            status(rc==0, "Imported into doc.files", out)

    
    st.divider()
    with st.expander("Chunking & Sectionizing", expanded=True):
        if st.button("Run chunker/sectionizer (runner.py)", use_container_width=True):
            rc, out = run([PYTHON_BIN, "-m", "ingestion.runner", "--stage", "chunk"])
            status(rc==0, "Chunks produced", out)

    with st.expander("Embedding", expanded=True):
        embed_limit = st.number_input("Embed limit", min_value=0, value=1000, help="Max chunks to embed this run (0 = no limit)")
        embed_batch = st.number_input("Embed batch", min_value=1, value=32, help="Batch size for SentenceTransformer encode() (32 safe for RTX 4050 6GB)")
        if st.button("Embed chunks", use_container_width=True):
            args = [
                PYTHON_BIN,
                "-m",
                "ingestion.runner",
                "--stage",
                "embed",
                "--embed-batch",
                str(int(embed_batch)),
            ]
            if int(embed_limit) > 0:
                args.extend(["--embed-limit", str(int(embed_limit))])
            rc, out = run(args)
            status(rc==0, "Embeddings produced", out)

    with st.expander("Upload to Weaviate", expanded=True):
        if st.button("Upload vectors", use_container_width=True):
            rc, out = run([PYTHON_BIN, "-m", "ingestion.runner", "--stage", "upload"])
            status(rc==0, "Vectors uploaded", out)

    st.caption("Runner reports should print counts: chunks, embeddings, vectors. See 'CLI contracts' in doc.md.")

# ---------- Metadata ----------
elif panel == "Metadata":
    st.header("Metadata Management")
    st.caption("View and search PubMed metadata: PMIDs, Authors, and MeSH Terms")

    from store import db as dbh

    # Get counts
    try:
        with dbh.connect() as conn:
            with conn.cursor() as cur:
                # Count PMIDs
                cur.execute("SELECT COUNT(*) FROM pubmed.papers")
                pmid_count = cur.fetchone()[0]

                # Count Authors
                cur.execute("SELECT COUNT(*) FROM pubmed.authors")
                author_count = cur.fetchone()[0]

                # Count MeSH Terms (distinct descriptors)
                cur.execute("""
                    SELECT COUNT(DISTINCT descriptor)
                    FROM pubmed.mesh
                """)
                mesh_count = cur.fetchone()[0]

        # Display overview cards
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("📄 PMIDs", f"{pmid_count:,}")

        with col2:
            st.metric("👤 Authors", f"{author_count:,}")

        with col3:
            st.metric("🏷️ MeSH Terms", f"{mesh_count:,}")

    except Exception as e:
        st.error(f"Failed to load metadata counts: {e}")

    st.divider()

    # Search functionality
    search_type = st.radio(
        "Search Type",
        ["PMIDs", "Authors", "MeSH Terms"],
        horizontal=True
    )

    if search_type == "PMIDs":
        st.subheader("🔍 Search PMIDs")
        search_term = st.text_input("Search by title or PMID", placeholder="Enter keywords...")

        if st.button("Search PMIDs") and search_term:
            try:
                with dbh.connect() as conn:
                    with conn.cursor() as cur:
                        cur.execute("""
                            SELECT pmid, title, year, journal
                            FROM pubmed.papers
                            WHERE title ILIKE %s OR CAST(pmid AS TEXT) LIKE %s
                            ORDER BY year DESC
                            LIMIT 50
                        """, (f"%{search_term}%", f"%{search_term}%"))

                        results = cur.fetchall()

                        if results:
                            st.success(f"Found {len(results)} papers")
                            for pmid, title, year, journal in results:
                                with st.container():
                                    st.markdown(f"**PMID: {pmid}** ({year})")
                                    st.caption(title)
                                    if journal:
                                        st.caption(f"📚 {journal}")
                                    st.divider()
                        else:
                            st.info("No results found")
            except Exception as e:
                st.error(f"Search failed: {e}")

    elif search_type == "Authors":
        st.subheader("🔍 Search Authors")
        search_term = st.text_input("Search by author name", placeholder="Enter author name...")

        if st.button("Search Authors") and search_term:
            try:
                with dbh.connect() as conn:
                    with conn.cursor() as cur:
                        cur.execute("""
                            SELECT
                                a.author_id,
                                a.fore_name,
                                a.last_name,
                                a.full_name,
                                COUNT(DISTINCT au.pmid) as paper_count
                            FROM pubmed.authors a
                            LEFT JOIN pubmed.authorships au ON au.author_id = a.author_id
                            WHERE
                                a.last_name ILIKE %s
                                OR a.fore_name ILIKE %s
                                OR a.full_name ILIKE %s
                            GROUP BY a.author_id, a.fore_name, a.last_name, a.full_name
                            ORDER BY paper_count DESC
                            LIMIT 50
                        """, (f"%{search_term}%", f"%{search_term}%", f"%{search_term}%"))

                        results = cur.fetchall()

                        if results:
                            st.success(f"Found {len(results)} authors")
                            for author_id, fore_name, last_name, full_name, paper_count in results:
                                with st.container():
                                    name = full_name or f"{fore_name} {last_name}".strip() or f"Author {author_id}"
                                    st.markdown(f"**{name}**")
                                    st.caption(f"📄 {paper_count} papers")
                                    st.divider()
                        else:
                            st.info("No results found")
            except Exception as e:
                st.error(f"Search failed: {e}")

    elif search_type == "MeSH Terms":
        st.subheader("🔍 Search MeSH Terms")
        search_term = st.text_input("Search by MeSH term", placeholder="Enter MeSH term...")

        if st.button("Search MeSH") and search_term:
            try:
                with dbh.connect() as conn:
                    with conn.cursor() as cur:
                        cur.execute("""
                            SELECT
                                descriptor as mesh_term,
                                COUNT(DISTINCT paper_id) as paper_count
                            FROM pubmed.mesh
                            WHERE descriptor ILIKE %s
                            GROUP BY descriptor
                            ORDER BY paper_count DESC
                            LIMIT 50
                        """, (f"%{search_term}%",))

                        results = cur.fetchall()

                        if results:
                            st.success(f"Found {len(results)} MeSH terms")
                            for mesh_term, paper_count in results:
                                with st.container():
                                    st.markdown(f"**{mesh_term}**")
                                    st.caption(f"📄 {paper_count} papers")
                                    st.divider()
                        else:
                            st.info("No results found")
            except Exception as e:
                st.error(f"Search failed: {e}")

    st.divider()

    # Metadata Management Operations
    with st.expander("⚙️ Metadata Management Operations", expanded=False):
        st.caption("Automatic processing triggered after PubMed ingestion")

        col1, col2, col3 = st.columns(3)

        with col1:
            if st.button("Vectorize Abstracts", use_container_width=True, help="Generate embeddings for new abstracts"):
                rc, out = run([
                    PYTHON_BIN,
                    str(APP_ROOT / "metadata/metadata_vectorization.py")
                ])
                status(rc==0, "Abstract Vectorization Complete", out)

        with col2:
            if st.button("Normalize Authors", use_container_width=True, help="Extract and normalize author names"):
                rc, out = run([
                    PYTHON_BIN,
                    str(APP_ROOT / "metadata/normalize_authors.py")
                ])
                status(rc==0, "Author Normalization Complete", out)

        with col3:
            if st.button("Normalize MeSH Terms", use_container_width=True, help="Extract unique MeSH descriptors"):
                rc, out = run([
                    PYTHON_BIN,
                    str(APP_ROOT / "metadata/normalize_mesh_terms.py")
                ])
                status(rc==0, "MeSH Normalization Complete", out)

        st.divider()

        if st.button("Run Full Metadata Pipeline", use_container_width=True, type="primary"):
            st.info("Running complete metadata management pipeline...")
            rc, out = run([
                "bash",
                str(APP_ROOT / "metadata/run_full_mdmng_pipeline.sh")
            ])
            status(rc==0, "Metadata Pipeline Complete", out)

# ---------- Research (v0.91 - Unified Search + Review/Question Modes) ----------
elif panel == "Research":
    from rag.llm import LLMClient
    from rag.pipeline import build_context, build_sciai_context, make_prompt, validate_citations
    from rag.retriever import WeavRetriever
    from research.prompts import load_prompts, save_prompts, SYSTEM_PROMPT
    # v0.91: Use unified search that searches both collections
    from research.query_router import search_both_collections, get_chunks_for_pmids, PaperResult
    from store import db as dbh

    # v0.91: Reset panel state when entering Research fresh
    if "prev_panel" not in st.session_state or st.session_state.get("prev_panel") != "Research":
        st.session_state["research_mode"] = None
        st.session_state["paper_results"] = []
        st.session_state["search_result"] = {}
        st.session_state["mesh_expansion"] = []
        st.session_state["mesh_matrix"] = {}
        st.session_state["last_answer"] = None  # Clear previous answer
        st.session_state["last_output_mode"] = None  # Clear output display mode
        st.session_state["ctx"] = ""
        st.session_state["sources"] = []
    st.session_state["prev_panel"] = "Research"

    # ========== MeSH Enhancement Functions ==========
    def get_mesh_similarity_matrix(pmids: list, conn) -> dict:
        """Get MeSH-based similarity between papers."""
        if not pmids:
            return {}
        pmid_array = [str(p) for p in pmids]
        with conn.cursor() as cur:
            cur.execute(
                "SELECT pmid1, pmid2, shared_terms, similarity_score, shared_descriptors "
                "FROM pubmed.mesh_similarity_matrix(%s::TEXT[])",
                (pmid_array,)
            )
            rows = cur.fetchall()
        # Build similarity dict: {(pmid1, pmid2): {shared_terms, score, descriptors}}
        result = {}
        for r in rows:
            key = (str(r[0]), str(r[1]))
            result[key] = {
                "shared_terms": r[2],
                "similarity_score": float(r[3]) if r[3] else 0.0,
                "shared_descriptors": r[4] or []
            }
        return result

    def expand_by_mesh(seed_pmids: list, conn, min_shared: int = 3, max_results: int = 50) -> list:
        """Find related papers by MeSH profile that weren't in vector search."""
        if not seed_pmids:
            return []
        pmid_array = [str(p) for p in seed_pmids]
        with conn.cursor() as cur:
            cur.execute(
                "SELECT pmid, shared_term_count, top_shared_descriptors, expansion_score "
                "FROM pubmed.expand_by_mesh(%s::TEXT[], %s, %s)",
                (pmid_array, min_shared, max_results)
            )
            rows = cur.fetchall()
        return [
            {
                "pmid": str(r[0]),
                "shared_term_count": r[1],
                "top_shared_descriptors": r[2] or [],
                "expansion_score": float(r[3]) if r[3] else 0.0
            }
            for r in rows
        ]

    def get_paper_mesh_profile(pmid: str, conn) -> list:
        """Get MeSH profile for a single paper."""
        with conn.cursor() as cur:
            cur.execute(
                "SELECT descriptor, idf, term_class, qualifier "
                "FROM pubmed.get_paper_mesh_profile(%s)",
                (str(pmid),)
            )
            rows = cur.fetchall()
        return [
            {
                "descriptor": r[0],
                "idf": float(r[1]) if r[1] else 0.0,
                "term_class": r[2],
                "qualifier": r[3]
            }
            for r in rows
        ]

    def fetch_paper_titles(pmids: list, conn) -> dict:
        """Fetch titles for a list of PMIDs."""
        if not pmids:
            return {}
        pmid_list = [str(p) for p in pmids]
        with conn.cursor() as cur:
            cur.execute(
                "SELECT pmid, title, year, journal FROM pubmed.papers WHERE pmid = ANY(%s)",
                (pmid_list,)
            )
            rows = cur.fetchall()
        return {str(r[0]): {"title": r[1], "year": r[2], "journal": r[3]} for r in rows}

    def enhance_results_with_mesh(chunks: list, mesh_matrix: dict, alpha: float = 0.1) -> list:
        """Add MeSH similarity info to chunks and optionally boost scores."""
        # Group chunks by PMID to find which papers have MeSH connections
        pmid_connections = {}
        for (p1, p2), data in mesh_matrix.items():
            if p1 not in pmid_connections:
                pmid_connections[p1] = []
            pmid_connections[p1].append({"pmid": p2, **data})
            if p2 not in pmid_connections:
                pmid_connections[p2] = []
            pmid_connections[p2].append({"pmid": p1, **data})

        # Enhance each chunk
        for chunk in chunks:
            pmid = str(chunk.get("pmid", ""))
            if pmid in pmid_connections:
                chunk["mesh_connections"] = pmid_connections[pmid]
                # Compute average MeSH similarity to other results
                avg_mesh_sim = sum(c["similarity_score"] for c in pmid_connections[pmid]) / len(pmid_connections[pmid])
                chunk["mesh_boost"] = avg_mesh_sim * alpha
                # Add boosted score
                orig_score = chunk.get("similarity", chunk.get("score", 0))
                chunk["combined_score"] = orig_score + chunk["mesh_boost"]
            else:
                chunk["mesh_connections"] = []
                chunk["mesh_boost"] = 0.0
                chunk["combined_score"] = chunk.get("similarity", chunk.get("score", 0))

        return chunks

    def fetch_bibliography_from_pg(pmids: list, conn) -> dict:
        """
        Fetch bibliography data from PostgreSQL for given PMIDs.
        Returns dict keyed by pmid with title, authors, journal, year, fulltext_url.
        """
        if not pmids:
            return {}

        pmid_list = [str(p) for p in pmids]
        result = {}

        with conn.cursor() as cur:
            # Fetch paper metadata
            placeholders = ",".join(["%s"] * len(pmid_list))
            cur.execute(f"""
                SELECT pmid, title, journal, year, doi, pmcid
                FROM pubmed.papers
                WHERE pmid IN ({placeholders})
            """, pmid_list)

            for row in cur.fetchall():
                pmid = str(row[0])
                doi = row[4]
                pmcid = row[5]
                # Determine fulltext URL: prefer PMC, then DOI
                fulltext_url = None
                if pmcid:
                    fulltext_url = f"https://www.ncbi.nlm.nih.gov/pmc/articles/{pmcid}/"
                elif doi:
                    fulltext_url = f"https://doi.org/{doi}"

                result[pmid] = {
                    'title': row[1] or 'Unknown title',
                    'journal': row[2] or '',
                    'year': row[3],
                    'doi': doi,
                    'fulltext_url': fulltext_url,
                    'has_pmc': bool(pmcid),
                    'authors': [],  # Will be filled next
                }

            # Fetch authors for each PMID
            cur.execute(f"""
                SELECT au.pmid, a.full_name, a.last_name, a.fore_name
                FROM pubmed.authorships au
                JOIN pubmed.authors a ON a.author_id = au.author_id
                WHERE au.pmid IN ({placeholders})
                ORDER BY au.pmid, au.author_name
            """, pmid_list)

            for row in cur.fetchall():
                pmid = str(row[0])
                if pmid in result:
                    author_name = row[1] or f"{row[3] or ''} {row[2] or ''}".strip()
                    if author_name and author_name not in result[pmid]['authors']:
                        result[pmid]['authors'].append(author_name)

        return result

    def format_authors_short(authors: list, max_authors: int = 3) -> str:
        """Format author list for display (first N authors + et al if more)."""
        if not authors:
            return "Unknown authors"
        if len(authors) <= max_authors:
            return ", ".join(authors)
        return ", ".join(authors[:max_authors]) + " et al."

    st.header("PD Research Assistant")
    st.caption("Ask questions about Parkinson's disease research across 200,000+ papers")

    # Display system prompt info
    with st.expander("System Role", expanded=False):
        st.info(SYSTEM_PROMPT)

    PROMPT_PATH = APP_ROOT / "research/prompts.json"
    store = load_prompts(PROMPT_PATH)

    # Box 1: Saved prompts selector
    st.subheader("📋 Saved Questions")
    choices = {p["label"]: p for p in store["prompts"]}

    # Initialize session state for tracking selection changes
    if "last_selected_prompt" not in st.session_state:
        st.session_state["last_selected_prompt"] = "-- New question --"

    if choices:
        sel_label = st.selectbox(
            "Select a saved question",
            ["-- New question --"] + list(choices.keys()),
            key="saved_prompts"
        )

        # Detect when selection changes and update the question
        if sel_label != st.session_state["last_selected_prompt"]:
            st.session_state["last_selected_prompt"] = sel_label
            if sel_label != "-- New question --":
                selected = choices[sel_label]
                st.session_state["question_box"] = selected["text"]
            else:
                st.session_state["question_box"] = ""

    # Box 2: Current question
    st.subheader("✍️ Your Question")
    question = st.text_area(
        "Enter or edit your research question",
        height=120,
        key="question_box"
    )

    # Save button
    col1, col2 = st.columns([3, 1])
    with col1:
        new_label = st.text_input("Save as:", placeholder="e.g., My question about alpha-synuclein")
    with col2:
        st.write("")  # spacing
        if st.button("💾 Save Question", use_container_width=True):
            if new_label and question:
                new_key = f"custom.{len(store['prompts'])}"
                store["prompts"].append({
                    "key": new_key,
                    "label": new_label,
                    "text": question,
                })
                save_prompts(PROMPT_PATH, store)
                st.success(f"✓ Saved: {new_label}")
                st.rerun()
            elif not new_label:
                st.warning("Enter a name to save the question")
            elif not question:
                st.warning("Enter a question to save")

    st.divider()

    # ========== STAGE 1: SEARCH SETTINGS (v0.9) ==========
    with st.expander("⚙️ Search Settings", expanded=False):

        # --- v0.9: Always search BOTH collections ---
        st.subheader("🔍 Search Parameters")
        st.caption("Searches both Fulltext and Metadata collections. Papers found in BOTH get a ranking boost.")

        col1, col2 = st.columns(2)

        with col1:
            initial_k = st.slider(
                "Max papers to retrieve",
                10, 200, 50,
                help="Maximum number of papers to return from search"
            )
            min_similarity = st.slider(
                "Min similarity threshold",
                0.0, 1.0, 0.30, 0.05,
                help="""Filter out low-quality matches:
• 0.30 = Default (permissive, recommended for exploration)
• 0.50 = Moderate filter
• 0.70 = Strict filter
• 0.80+ = Very strict (may return few results)"""
            )

        with col2:
            cross_bonus = st.slider(
                "Cross-collection bonus",
                0.0, 0.30, 0.15, 0.05,
                help="Papers appearing in BOTH collections get this bonus to their ranking score"
            )
            max_chunks_per_paper = st.slider(
                "Max chunks per paper",
                1, 10, 3,
                help="Deduplication: keep only top N chunks per paper"
            )

        st.divider()

        # --- MeSH Enhancement Settings ---
        # NOTE: LLM Settings moved to Review/Question sub-panels (v0.91)
        st.subheader("🧬 MeSH Enhancement")

        mesh_enabled = st.checkbox(
            "Enable MeSH enhancement",
            value=True,
            help="Use MeSH term similarity to improve clustering and find related papers"
        )

        if mesh_enabled:
            col_mesh1, col_mesh2 = st.columns(2)
            with col_mesh1:
                mesh_top_n = st.slider(
                    "Papers for MeSH analysis",
                    5, 50, 20,
                    help="Number of top vector search results to analyze for MeSH similarity"
                )
                mesh_alpha = st.slider(
                    "MeSH score weight (α)",
                    0.0, 0.5, 0.1, 0.05,
                    help="Weight for combining MeSH similarity with vector score: combined = vector + (mesh × α)"
                )
            with col_mesh2:
                mesh_min_shared = st.slider(
                    "Min shared MeSH terms",
                    2, 10, 4,
                    help="Minimum shared distinctive MeSH terms for expansion"
                )
                mesh_max_expand = st.slider(
                    "Max expansion results",
                    10, 100, 20,
                    help="Maximum papers to find via MeSH expansion"
                )
        else:
            mesh_top_n = 20
            mesh_alpha = 0.1
            mesh_min_shared = 4
            mesh_max_expand = 20

    # ========== SEARCH BUTTON (v0.91) ==========
    # Use flag-based approach for reliable button handling
    if st.button("🔍 Search Papers", use_container_width=True, type="primary"):
        if not question:
            st.warning("Please enter a question first")
        else:
            st.session_state["trigger_search"] = True

    # Execute search when triggered (separated from button for reliability)
    if st.session_state.get("trigger_search"):
        st.session_state["trigger_search"] = False
        # Clear previous results before new search
        st.session_state["last_answer"] = None
        st.session_state["last_output_mode"] = None
        st.session_state["ctx"] = ""
        st.session_state["sources"] = []

        with st.spinner("Searching both collections..."):
            # Store search configuration (v0.91)
            search_config = {
                'initial_k': initial_k,
                'min_similarity': min_similarity,
                'cross_bonus': cross_bonus,
                'max_chunks_per_paper': max_chunks_per_paper,
                'mesh_enabled': mesh_enabled,
                'mesh_top_n': mesh_top_n,
                'mesh_alpha': mesh_alpha,
                'mesh_min_shared': mesh_min_shared,
                'mesh_max_expand': mesh_max_expand,
            }

            # v0.91: Use unified search_both_collections()
            try:
                paper_results = search_both_collections(
                    query=question,
                    k=initial_k,
                    min_similarity=min_similarity,
                    cross_collection_bonus=cross_bonus,
                    max_chunks_per_paper=max_chunks_per_paper,
                )
            except Exception as e:
                st.error(f"Search failed: {e}")
                import traceback
                st.code(traceback.format_exc())
                paper_results = []

            # Store results in session state
            st.session_state["paper_results"] = paper_results
            st.session_state["search_config"] = search_config
            st.session_state["current_question"] = question
            st.session_state["research_mode"] = None  # Reset mode after new search

            # Convert to legacy format for compatibility
            all_chunks = []
            for pr in paper_results:
                all_chunks.extend(pr.chunks)

            search_result = {
                'query_type': 'content',
                'chunks': all_chunks,
                'paper_results': paper_results,
            }
            st.session_state["search_result"] = search_result

            # Display results summary
            if paper_results:
                # Count source distribution
                ft_count = sum(1 for r in paper_results if 'FT' in r.sources)
                md_count = sum(1 for r in paper_results if 'MD' in r.sources)
                both_count = sum(1 for r in paper_results if r.source_label == 'BOTH')

                st.success(f"✓ Found {len(paper_results)} papers ({len(all_chunks)} chunks)")
                st.caption(f"Sources: FT={ft_count}, MD={md_count}, BOTH={both_count} | Similarity: {min(r.best_similarity for r in paper_results):.3f} - {max(r.best_similarity for r in paper_results):.3f}")
            else:
                st.warning("No papers found matching your query. Try lowering the similarity threshold.")
                st.session_state["ctx"] = ""
                st.session_state["sources"] = []

            # ========== MeSH ENHANCEMENT ==========
            if mesh_enabled and search_result.get('chunks'):
                chunks = search_result['chunks']
                # Extract unique PMIDs from top N chunks
                seen_pmids = set()
                top_pmids = []
                for c in chunks:
                    pmid = str(c.get('pmid', ''))
                    if pmid and pmid not in seen_pmids:
                        seen_pmids.add(pmid)
                        top_pmids.append(pmid)
                        if len(top_pmids) >= mesh_top_n:
                            break

                if top_pmids:
                    with st.spinner("🧬 Analyzing MeSH similarity..."):
                        try:
                            with dbh.connect() as conn:
                                # Get MeSH similarity matrix
                                mesh_matrix = get_mesh_similarity_matrix(top_pmids, conn)

                                # Enhance chunks with MeSH info
                                enhanced_chunks = enhance_results_with_mesh(
                                    chunks, mesh_matrix, alpha=mesh_alpha
                                )
                                search_result['chunks'] = enhanced_chunks
                                st.session_state["search_result"] = search_result

                                # Get expansion papers
                                expansion_papers = expand_by_mesh(
                                    top_pmids, conn,
                                    min_shared=mesh_min_shared,
                                    max_results=mesh_max_expand
                                )

                                # Fetch titles for expansion papers
                                if expansion_papers:
                                    exp_pmids = [p['pmid'] for p in expansion_papers]
                                    titles = fetch_paper_titles(exp_pmids, conn)
                                    for p in expansion_papers:
                                        info = titles.get(p['pmid'], {})
                                        p['title'] = info.get('title', 'Unknown')
                                        p['year'] = info.get('year', '')
                                        p['journal'] = info.get('journal', '')

                                st.session_state["mesh_matrix"] = mesh_matrix
                                st.session_state["mesh_expansion"] = expansion_papers

                                # Summary
                                mesh_pairs = len(mesh_matrix)
                                st.success(f"🧬 MeSH: {mesh_pairs} similarity pairs, {len(expansion_papers)} expansion papers")

                        except Exception as e:
                            st.warning(f"⚠️ MeSH enhancement failed: {e}")
                            st.session_state["mesh_matrix"] = {}
                            st.session_state["mesh_expansion"] = []
            else:
                st.session_state["mesh_matrix"] = {}
                st.session_state["mesh_expansion"] = []

            # Show any errors
            if search_result.get('errors'):
                for source, error in search_result['errors'].items():
                    st.warning(f"⚠️ {source} error: {error}")

    # ========== v0.91: NAVIGATION BUTTONS (after search) ==========
    paper_results = st.session_state.get("paper_results", [])
    research_mode = st.session_state.get("research_mode")

    if paper_results and not research_mode:
        st.divider()
        st.subheader("Next Step")
        col1, col2 = st.columns(2)

        with col1:
            if st.button("📝 Review", use_container_width=True, help="Manual paper selection for formal reviews"):
                st.session_state["research_mode"] = "review"
                st.session_state["last_output_mode"] = None  # Clear previous output
                st.rerun()

        with col2:
            if st.button("❓ Question", use_container_width=True, help="Quick answer with parameter-based selection"):
                st.session_state["research_mode"] = "question"
                st.session_state["last_output_mode"] = None  # Clear previous output
                st.rerun()

        # ========== MeSH PANELS (only in first panel) ==========
        mesh_expansion = st.session_state.get("mesh_expansion", [])
        if mesh_expansion:
            with st.expander(f"🧬 Related Papers by MeSH Profile ({len(mesh_expansion)} papers)", expanded=False):
                st.caption("These papers share MeSH term profiles with your search results but were not found by vector search.")
                import pandas as pd
                exp_data = []
                for p in mesh_expansion:
                    exp_data.append({
                        "PMID": p.get('pmid', ''),
                        "Title": p.get('title', 'Unknown')[:80] + ("..." if len(p.get('title', '')) > 80 else ""),
                        "Year": p.get('year', ''),
                        "Shared Terms": p.get('shared_term_count', 0),
                        "Score": f"{p.get('expansion_score', 0):.3f}",
                        "Top MeSH": ", ".join(p.get('top_shared_descriptors', [])[:3])
                    })
                df_exp = pd.DataFrame(exp_data)
                st.dataframe(df_exp, use_container_width=True, hide_index=True)

        mesh_matrix = st.session_state.get("mesh_matrix", {})
        if mesh_matrix:
            with st.expander("🔗 MeSH Similarity Between Results", expanded=False):
                st.caption("Papers that share distinctive MeSH terms with each other.")
                connections = []
                for (p1, p2), data in mesh_matrix.items():
                    connections.append({
                        "Paper 1": p1,
                        "Paper 2": p2,
                        "Shared Terms": data.get('shared_terms', 0),
                        "Similarity": f"{data.get('similarity_score', 0):.3f}",
                        "Shared MeSH": ", ".join(data.get('shared_descriptors', [])[:3])
                    })
                if connections:
                    import pandas as pd
                    df_conn = pd.DataFrame(connections)
                    df_conn = df_conn.sort_values("Similarity", ascending=False)
                    st.dataframe(df_conn, use_container_width=True, hide_index=True)

    # ========== v0.91: REVIEW SUB-PANEL ==========
    elif research_mode == "review":
        st.divider()
        st.subheader("📝 Review Mode")

        if st.button("← Back to Search Results", key="rev_back"):
            st.session_state["research_mode"] = None
            st.session_state["last_output_mode"] = None  # Clear output display
            st.rerun()

        st.divider()

        # 1. Paper Selection
        st.markdown("### Select Papers to Include")
        import pandas as pd
        df_data = []
        for r in paper_results:
            df_data.append({
                'Select': r.ranking_score >= 0.6,
                'PMID': r.pmid,
                'Title': r.title[:60] + '...' if len(r.title) > 60 else r.title,
                'Year': str(r.year) if r.year else '',
                'Sim': f"{r.best_similarity:.3f}",
                'Source': r.source_label,
                'Chunks': r.chunk_count,
            })

        df = pd.DataFrame(df_data)
        edited_df = st.data_editor(
            df,
            column_config={
                "Select": st.column_config.CheckboxColumn("✓", default=False, width="small"),
                "PMID": st.column_config.TextColumn("PMID", width="small"),
                "Title": st.column_config.TextColumn("Title", width="large"),
                "Year": st.column_config.TextColumn("Year", width="small"),
                "Sim": st.column_config.TextColumn("Sim", width="small"),
                "Source": st.column_config.TextColumn("Src", width="small"),
                "Chunks": st.column_config.NumberColumn("#", width="small"),
            },
            hide_index=True,
            use_container_width=True,
            key="review_paper_selector"
        )

        selected_pmids = edited_df[edited_df['Select']]['PMID'].tolist()

        # 2. Manual PMID Addition
        st.markdown("### Add Additional PMIDs")
        manual_pmids = st.text_area(
            "Enter PMIDs (one per line or comma-separated)",
            height=100,
            placeholder="12345678\n23456789\n...",
            key="review_manual_pmids"
        )
        if manual_pmids:
            for line in manual_pmids.split('\n'):
                for p in line.split(','):
                    p = p.strip()
                    if p and p not in selected_pmids:
                        selected_pmids.append(p)

        # 2b. Related Papers by MeSH Profile
        mesh_expansion = st.session_state.get("mesh_expansion", [])
        if mesh_expansion:
            with st.expander(f"🧬 Related Papers by MeSH Profile ({len(mesh_expansion)} papers)", expanded=False):
                st.caption("These papers share MeSH term profiles with your search results but were not found by vector search. Check papers to add them to your selection.")
                import pandas as pd
                mesh_data = []
                for p in mesh_expansion:
                    mesh_data.append({
                        'Add': False,
                        'PMID': p.get('pmid', ''),
                        'Title': p.get('title', 'Unknown')[:60] + ("..." if len(p.get('title', '')) > 60 else ""),
                        'Year': str(p.get('year', '')) if p.get('year') else '',
                        'Shared Terms': p.get('shared_term_count', 0),
                        'Score': f"{p.get('expansion_score', 0):.3f}",
                    })
                df_mesh = pd.DataFrame(mesh_data)
                edited_mesh_df = st.data_editor(
                    df_mesh,
                    column_config={
                        "Add": st.column_config.CheckboxColumn("✓", default=False, width="small"),
                        "PMID": st.column_config.TextColumn("PMID", width="small"),
                        "Title": st.column_config.TextColumn("Title", width="large"),
                        "Year": st.column_config.TextColumn("Year", width="small"),
                        "Shared Terms": st.column_config.NumberColumn("Shared", width="small"),
                        "Score": st.column_config.TextColumn("Score", width="small"),
                    },
                    hide_index=True,
                    use_container_width=True,
                    key="review_mesh_selector"
                )
                # Add selected MeSH papers to the selection
                mesh_selected = edited_mesh_df[edited_mesh_df['Add']]['PMID'].tolist()
                for pmid in mesh_selected:
                    if pmid and pmid not in selected_pmids:
                        selected_pmids.append(pmid)
                if mesh_selected:
                    st.success(f"Added {len(mesh_selected)} papers from MeSH expansion")

        st.info(f"Selected: **{len(selected_pmids)}** papers")
        st.session_state['selected_pmids'] = selected_pmids

        # 3. Sections to Include
        st.markdown("### Sections to Include")
        col1, col2 = st.columns(2)
        with col1:
            inc_findings = st.checkbox("Key Findings", value=True, key="rev_findings")
            inc_contradictions = st.checkbox("Contradictory Evidence", value=True, key="rev_contra")
            inc_gaps = st.checkbox("Research Gaps", value=True, key="rev_gaps")
        with col2:
            inc_timeline = st.checkbox("Timeline/Evolution", value=False, key="rev_timeline")
            inc_methods = st.checkbox("Methodological Trends", value=False, key="rev_methods")
            inc_future = st.checkbox("Future Directions", value=True, key="rev_future")

        st.divider()

        # 4. LLM Settings
        st.markdown("### LLM Settings")
        col1, col2 = st.columns(2)
        with col1:
            provider = st.selectbox("Provider", ["deepseek", "openai", "anthropic", "kimi"], index=0, key="rev_provider")
            if provider == "openai":
                default_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            elif provider == "deepseek":
                default_model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
            elif provider == "kimi":
                default_model = os.getenv("KIMI_MODEL", "moonshot-v1-8k")
            else:
                default_model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5-20250929")
            model = st.text_input("Model", value=default_model, key="rev_model")
            max_ctx = st.slider("Max context (chars)", 5000, 50000, 20000, 500, key="rev_ctx")
        with col2:
            temp = st.slider("Temperature", 0.0, 1.0, 0.3, 0.05, key="rev_temp")
            max_tokens_response = st.slider("Max response tokens", 1000, 8000, 4000, 500, key="rev_tokens")

        st.divider()

        # 5. Generate Review Button
        if st.button("📝 Generate Review", type="primary", use_container_width=True):
            if not selected_pmids:
                st.warning("Please select at least one paper")
            else:
                # Build sections list
                sections = []
                if inc_findings: sections.append("Key Findings")
                if inc_contradictions: sections.append("Contradictory Evidence")
                if inc_gaps: sections.append("Research Gaps")
                if inc_timeline: sections.append("Timeline and Evolution")
                if inc_methods: sections.append("Methodological Trends")
                if inc_future: sections.append("Future Directions")
                if not sections: sections = ["Key Findings", "Research Gaps"]

                # Get chunks for selected papers
                selected_chunks = get_chunks_for_pmids(selected_pmids, paper_results)
                if selected_chunks:
                    ctx, sources, valid_pmids = build_sciai_context(selected_chunks, max_chars=max_ctx)
                    st.session_state["ctx"] = ctx
                    st.session_state["sources"] = sources
                    st.session_state["valid_pmids"] = valid_pmids

                    with st.spinner("Generating review..."):
                        llm = LLMClient(provider=provider, model=model)
                        review_sections = []

                        section_prompts = {
                            "Key Findings": "Summarize the main findings. Focus on consensus and significant discoveries. Cite PMIDs.",
                            "Contradictory Evidence": "Identify contradictions and debates. Explain disagreements. Cite PMIDs.",
                            "Research Gaps": "Identify unanswered questions and limitations. Cite PMIDs.",
                            "Timeline and Evolution": "Describe how understanding evolved over time. Cite PMIDs.",
                            "Methodological Trends": "Analyze research methods and improvements. Cite PMIDs.",
                            "Future Directions": "Suggest promising future research directions. Cite PMIDs.",
                        }

                        for section_name in sections:
                            prompt = f"""Write the content for a literature review section about "{section_name}".

TOPIC: {question}

LITERATURE:
{ctx[:25000]}

INSTRUCTIONS: {section_prompts.get(section_name, "Analyze this aspect. Cite PMIDs.")}

IMPORTANT: Do NOT include the section heading/title - just write the content paragraphs directly.
Write 3-5 paragraphs. Always cite PMIDs in parentheses."""

                            try:
                                content = llm.chat(prompt, temperature=temp, max_tokens=max_tokens_response)
                                # Strip any leading markdown headings the LLM might still include
                                import re
                                content = re.sub(r'^#+\s*' + re.escape(section_name) + r'\s*\n+', '', content, flags=re.IGNORECASE)
                                content = re.sub(r'^#+\s*\n+', '', content)  # Remove any other leading headings
                                review_sections.append({"name": section_name, "content": content.strip()})
                            except Exception as e:
                                st.error(f"Error generating {section_name}: {e}")

                        # Store output in session state
                        full_review = "\n\n".join([f"## {s['name']}\n{s['content']}" for s in review_sections])

                        # Validate citations
                        citation_validation = validate_citations(full_review, valid_pmids)
                        st.session_state["citation_validation"] = citation_validation

                        st.session_state["last_answer"] = full_review
                        st.session_state["last_k"] = len(selected_pmids)
                        st.session_state["last_max_tokens"] = max_tokens_response
                        st.session_state["last_model"] = model
                        st.session_state["last_temperature"] = temp
                        st.session_state["last_max_ctx"] = max_ctx
                        st.session_state["last_provider"] = provider
                        st.session_state["last_output_mode"] = "review"
                        st.session_state["last_selected_chunks"] = selected_chunks

                        # Show citation stats
                        if citation_validation['invalid_pmids']:
                            st.warning(f"⚠️ Found {len(citation_validation['invalid_pmids'])} citations to PMIDs not in sources: {citation_validation['invalid_pmids']}")
                        st.success(f"✓ Review generated! ({citation_validation['citation_count']} citations, {len(citation_validation['cited_pmids'])} unique PMIDs)")
                else:
                    st.warning("No content found for selected papers")

        # ===== PERSISTENT OUTPUT DISPLAY (Review Mode) =====
        if st.session_state.get("last_answer") and st.session_state.get("last_output_mode") == "review":
            st.divider()
            current_question = st.session_state.get("current_question", question)
            st.subheader(f"📄 Literature Review: {current_question}")
            st.markdown(st.session_state["last_answer"])

            # Show bibliography with clickable links - fetched from PostgreSQL
            sources = st.session_state.get("sources", [])
            selected_chunks = st.session_state.get("last_selected_chunks", [])
            if sources or selected_chunks:
                with st.expander("📚 Bibliography", expanded=True):
                    # Collect unique PMIDs from chunks and sources
                    all_pmids = set()
                    for chunk in selected_chunks:
                        if isinstance(chunk, dict) and chunk.get('pmid'):
                            all_pmids.add(str(chunk.get('pmid')))
                    for src in sources:
                        if isinstance(src, dict) and src.get('pmid'):
                            all_pmids.add(str(src.get('pmid')))

                    # Fetch bibliography data from PostgreSQL
                    if all_pmids:
                        try:
                            with dbh.connect() as conn:
                                bib_data = fetch_bibliography_from_pg(list(all_pmids), conn)
                        except Exception as e:
                            st.warning(f"Could not fetch bibliography from database: {e}")
                            bib_data = {}

                        # Display bibliography: Title (link)|Author|Journal|Year|PMID (link)
                        for i, pmid in enumerate(sorted(all_pmids), 1):
                            pubmed_url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
                            if pmid in bib_data:
                                info = bib_data[pmid]
                                title = info.get('title', 'Unknown title')
                                authors = format_authors_short(info.get('authors', []))
                                journal = info.get('journal', '')
                                year = info.get('year', '')
                                fulltext_url = info.get('fulltext_url')

                                # Build citation with title link to fulltext if available
                                if fulltext_url:
                                    title_part = f"[{title}]({fulltext_url})"
                                else:
                                    title_part = title

                                citation_parts = [title_part]
                                if authors:
                                    citation_parts.append(authors)
                                if journal:
                                    citation_parts.append(journal)
                                if year:
                                    citation_parts.append(str(year))
                                citation_parts.append(f"[PMID:{pmid}]({pubmed_url})")

                                st.markdown(f"{i}. {' | '.join(citation_parts)}")
                            else:
                                st.markdown(f"{i}. [PMID:{pmid}]({pubmed_url})")

            # Documentation section
            with st.expander("📋 Documentation", expanded=False):
                search_config = st.session_state.get("search_config", {})
                selected_chunks = st.session_state.get("last_selected_chunks", [])
                doc_data = {
                    "LLM": f"{st.session_state.get('last_provider', 'N/A')} / {st.session_state.get('last_model', 'N/A')}",
                    "Mode": "Review",
                    "RAGstore": "Weaviate",
                    "Articles": st.session_state.get("last_k", 0),
                    "Chunks": len(selected_chunks) if selected_chunks else 0,
                    "Similarity Threshold": search_config.get("min_similarity", "N/A"),
                    "MeSH Considered": "Yes" if search_config.get("mesh_enabled", False) else "No",
                }
                st.markdown("| Parameter | Value |")
                st.markdown("|-----------|-------|")
                for key, value in doc_data.items():
                    st.markdown(f"| {key} | {value} |")

            # Save/Copy buttons (persistent)
            st.divider()
            col_save, col_copy = st.columns(2)
            search_config = st.session_state.get("search_config", {})
            selected_chunks = st.session_state.get("last_selected_chunks", [])
            formatted_output = format_research_output(
                query=current_question,
                answer=st.session_state["last_answer"],
                sources=st.session_state.get("sources", []),
                chunks=selected_chunks,
                k=st.session_state.get("last_k", 0),
                max_tokens=st.session_state.get("last_max_tokens", 4000),
                model=st.session_state.get("last_model", ""),
                collection="FT+MD",
                search_config=search_config,
                temperature=st.session_state.get("last_temperature"),
                max_ctx=st.session_state.get("last_max_ctx"),
                provider=st.session_state.get("last_provider"),
            )
            with col_save:
                if st.button("💾 Save", use_container_width=True, key="rev_save"):
                    try:
                        filepath = save_research_output(formatted_output)
                        st.success(f"Saved to {filepath}")
                    except Exception as e:
                        st.error(f"Save failed: {e}")
            with col_copy:
                if st.button("📋 Copy", use_container_width=True, key="rev_copy"):
                    import streamlit.components.v1 as components
                    import base64
                    b64_content = base64.b64encode(formatted_output.encode()).decode()
                    copy_js = f"""
                    <script>
                        const content = atob("{b64_content}");
                        navigator.clipboard.writeText(content);
                    </script>
                    <p style="color: #16a34a; font-size: 14px;">✓ Copied to clipboard!</p>
                    """
                    components.html(copy_js, height=30)

    # ========== v0.91: QUESTION SUB-PANEL ==========
    elif research_mode == "question":
        st.divider()
        st.subheader("❓ Question Mode")

        if st.button("← Back to Search Results", key="q_back"):
            st.session_state["research_mode"] = None
            st.session_state["last_output_mode"] = None  # Clear output display
            st.rerun()

        st.divider()

        # 1. Parameter-based Selection
        st.markdown("### Selection Parameters")
        col1, col2 = st.columns(2)
        with col1:
            final_k = st.slider("Max Papers (K)", 5, 100, 20, key="q_final_k")
            final_sim = st.slider("Min Similarity", 0.0, 1.0, 0.55, 0.05, key="q_final_sim")
        with col2:
            st.caption("Papers above similarity threshold will be used")
            filtered_results = [r for r in paper_results if r.best_similarity >= final_sim][:final_k]
            st.info(f"Selected: **{len(filtered_results)}** papers")

        selected_pmids = [r.pmid for r in filtered_results]
        st.session_state['selected_pmids'] = selected_pmids

        st.divider()

        # 1b. Extend Query to ClSciAI_Misc
        st.markdown("### Additional Sources")
        include_misc = st.checkbox(
            "Include ClSciAI_Misc (websites, uploads)",
            value=False,
            key="q_include_misc",
            help="Also search the Misc collection containing websites, uploaded documents, and other non-scientific sources"
        )
        if include_misc:
            misc_col1, misc_col2 = st.columns(2)
            with misc_col1:
                misc_max_chunks = st.slider(
                    "Max Misc chunks",
                    1, 20, 5,
                    key="q_misc_max_chunks",
                    help="Maximum number of chunks from Misc collection"
                )
            with misc_col2:
                misc_min_sim = st.slider(
                    "Misc min similarity",
                    0.0, 1.0, 0.60, 0.05,
                    key="q_misc_min_sim",
                    help="Higher threshold recommended for non-scientific sources"
                )
            st.caption("⚠️ Non-scientific sources will be labeled as [Source:N] in context (no PMID)")

        st.divider()

        # 2. LLM Settings
        st.markdown("### LLM Settings")
        col1, col2 = st.columns(2)
        with col1:
            provider = st.selectbox("Provider", ["deepseek", "openai", "anthropic", "kimi"], index=0, key="q_provider")
            if provider == "openai":
                default_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            elif provider == "deepseek":
                default_model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
            elif provider == "kimi":
                default_model = os.getenv("KIMI_MODEL", "moonshot-v1-8k")
            else:
                default_model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5-20250929")
            model = st.text_input("Model", value=default_model, key="q_model")
            max_ctx = st.slider("Max context (chars)", 5000, 50000, 15000, 500, key="q_ctx")
        with col2:
            temp = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05, key="q_temp")
            max_tokens_response = st.slider("Max response tokens", 500, 4000, 2000, 100, key="q_tokens")

        st.divider()

        # 3. Generate Answer Button
        if st.button("💬 Get Answer", type="primary", use_container_width=True):
            if not selected_pmids and not include_misc:
                st.warning("No papers match the current filters. Try lowering the similarity threshold.")
            elif not question:
                st.warning("Please enter a question first")
            else:
                # Get chunks for selected papers
                selected_chunks = get_chunks_for_pmids(selected_pmids, paper_results)

                # If include_misc is enabled, also search the Misc collection
                if include_misc:
                    try:
                        from rag.retriever import WeavRetriever
                        weav_url = os.getenv("WEAVIATE_URL", "http://127.0.0.1:8080")
                        embed_model = os.getenv("EMBED_MODEL_NAME", "pritamdeka/S-PubMedBert-MS-MARCO")
                        misc_retriever = WeavRetriever(
                            weav_url=weav_url,
                            class_chunk="ClSciAI_Misc",
                            embed_model=embed_model,
                            normalize=True,
                        )
                        # Use dedicated Misc settings (with sensible defaults if not set)
                        misc_k = st.session_state.get("q_misc_max_chunks", 5)
                        misc_threshold = st.session_state.get("q_misc_min_sim", 0.60)

                        # Search with extra margin to allow proper filtering
                        misc_chunks_raw = misc_retriever.search_chunks(question, k=misc_k * 3)

                        # Filter by similarity threshold
                        misc_chunks = [
                            c for c in misc_chunks_raw
                            if c.get('similarity', c.get('score', 0)) >= misc_threshold
                        ][:misc_k]  # Limit to max chunks

                        # Add source label and show details
                        for c in misc_chunks:
                            c['source_collection'] = 'Misc'

                        if misc_chunks:
                            # Show what's being added with similarity scores
                            misc_details = []
                            for c in misc_chunks:
                                sim = c.get('similarity', c.get('score', 0))
                                title = c.get('title', c.get('origin_name', 'Unknown'))[:40]
                                misc_details.append(f"• {title}... (sim: {sim:.2f})")
                            st.info(f"Added {len(misc_chunks)} Misc chunks:\n" + "\n".join(misc_details))
                            selected_chunks.extend(misc_chunks)
                        else:
                            st.caption(f"No Misc chunks above similarity threshold ({misc_threshold})")
                    except Exception as e:
                        st.warning(f"Misc collection search failed: {e}")

                if selected_chunks:
                    ctx, sources, valid_pmids = build_sciai_context(selected_chunks, max_chars=max_ctx)
                    st.session_state["ctx"] = ctx
                    st.session_state["sources"] = sources
                    st.session_state["valid_pmids"] = valid_pmids

                    with st.spinner("Analyzing research and generating answer..."):
                        full_prompt = f"{SYSTEM_PROMPT}\n\n{make_prompt(question, ctx)}"
                        llm = LLMClient(provider=provider, model=model)
                        try:
                            out = llm.chat(full_prompt, temperature=temp, max_tokens=max_tokens_response)

                            # Validate citations
                            citation_validation = validate_citations(out, valid_pmids)
                            st.session_state["citation_validation"] = citation_validation

                            # Store output in session state
                            st.session_state["last_answer"] = out
                            st.session_state["last_k"] = len(selected_pmids)
                            st.session_state["last_max_tokens"] = max_tokens_response
                            st.session_state["last_model"] = model
                            st.session_state["last_temperature"] = temp
                            st.session_state["last_max_ctx"] = max_ctx
                            st.session_state["last_provider"] = provider
                            st.session_state["last_output_mode"] = "question"
                            st.session_state["last_selected_chunks"] = selected_chunks

                            # Show citation stats
                            if citation_validation['invalid_pmids']:
                                st.warning(f"⚠️ Found {len(citation_validation['invalid_pmids'])} citations to PMIDs not in sources: {citation_validation['invalid_pmids']}")
                            st.success(f"✓ Answer generated! ({citation_validation['citation_count']} citations, {len(citation_validation['cited_pmids'])} unique PMIDs)")

                        except Exception as exc:
                            st.error(f"LLM error: {exc}")
                else:
                    st.warning("No content found for selected papers")

        # ===== PERSISTENT OUTPUT DISPLAY (Question Mode) =====
        if st.session_state.get("last_answer") and st.session_state.get("last_output_mode") == "question":
            st.divider()
            st.subheader("📊 Answer")
            st.write(st.session_state["last_answer"])

            # Show sources with clickable PubMed links - fetched from PostgreSQL
            sources = st.session_state.get("sources", [])
            selected_chunks = st.session_state.get("last_selected_chunks", [])
            if sources or selected_chunks:
                with st.expander("📚 Sources", expanded=True):
                    st.markdown("**References cited in this answer:**")

                    # Collect unique PMIDs and Misc sources separately
                    all_pmids = set()
                    misc_sources = []
                    for chunk in selected_chunks:
                        if isinstance(chunk, dict):
                            if chunk.get('source_collection') == 'Misc':
                                # Misc chunk - collect separately
                                misc_sources.append({
                                    'title': chunk.get('title', chunk.get('origin_name', 'Unknown')),
                                    'source': chunk.get('source', 'misc'),
                                    'url': chunk.get('origin_url', ''),
                                })
                            elif chunk.get('pmid'):
                                all_pmids.add(str(chunk.get('pmid')))
                    for src in sources:
                        if isinstance(src, dict) and src.get('pmid'):
                            all_pmids.add(str(src.get('pmid')))

                    # Fetch bibliography data from PostgreSQL for PubMed sources
                    bib_data = {}
                    if all_pmids:
                        try:
                            with dbh.connect() as conn:
                                bib_data = fetch_bibliography_from_pg(list(all_pmids), conn)
                        except Exception as e:
                            st.warning(f"Could not fetch bibliography from database: {e}")

                    # Display PubMed sources: Title (link)|Author|Journal|Year|PMID (link)
                    i = 0
                    for pmid in sorted(all_pmids):
                        i += 1
                        pubmed_url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
                        if pmid in bib_data:
                            info = bib_data[pmid]
                            title = info.get('title', 'Unknown title')
                            authors = format_authors_short(info.get('authors', []))
                            journal = info.get('journal', '')
                            year = info.get('year', '')
                            fulltext_url = info.get('fulltext_url')

                            # Build citation with title link to fulltext if available
                            if fulltext_url:
                                title_part = f"[{title}]({fulltext_url})"
                            else:
                                title_part = title

                            citation_parts = [title_part]
                            if authors:
                                citation_parts.append(authors)
                            if journal:
                                citation_parts.append(journal)
                            if year:
                                citation_parts.append(str(year))
                            citation_parts.append(f"[PMID:{pmid}]({pubmed_url})")

                            st.markdown(f"{i}. {' | '.join(citation_parts)}")
                        else:
                            st.markdown(f"{i}. [PMID:{pmid}]({pubmed_url})")

                    # Display Misc sources
                    if misc_sources:
                        st.markdown("---")
                        st.markdown("**Other Sources:**")
                        seen_titles = set()
                        for src in misc_sources:
                            title = src.get('title', 'Unknown')
                            if title in seen_titles:
                                continue
                            seen_titles.add(title)
                            i += 1
                            url = src.get('url', '')
                            source_type = src.get('source', 'misc')
                            if url:
                                st.markdown(f"{i}. [{title}]({url}) ({source_type})")
                            else:
                                st.markdown(f"{i}. {title} ({source_type})")

            # Documentation section
            with st.expander("📋 Documentation", expanded=False):
                search_config = st.session_state.get("search_config", {})
                selected_chunks = st.session_state.get("last_selected_chunks", [])
                include_misc = st.session_state.get("q_include_misc", False)
                doc_data = {
                    "LLM": f"{st.session_state.get('last_provider', 'N/A')} / {st.session_state.get('last_model', 'N/A')}",
                    "Mode": "Question",
                    "RAGstore": "Weaviate" + (" + Misc" if include_misc else ""),
                    "Articles": st.session_state.get("last_k", 0),
                    "Chunks": len(selected_chunks) if selected_chunks else 0,
                    "Similarity Threshold": search_config.get("min_similarity", "N/A"),
                    "MeSH Considered": "Yes" if search_config.get("mesh_enabled", False) else "No",
                }
                st.markdown("| Parameter | Value |")
                st.markdown("|-----------|-------|")
                for key, value in doc_data.items():
                    st.markdown(f"| {key} | {value} |")

            # Save/Copy buttons (persistent)
            st.divider()
            col_save, col_copy = st.columns(2)
            search_config = st.session_state.get("search_config", {})
            selected_chunks = st.session_state.get("last_selected_chunks", [])
            current_question = st.session_state.get("current_question", "")
            formatted_output = format_research_output(
                query=current_question,
                answer=st.session_state["last_answer"],
                sources=sources,
                chunks=selected_chunks,
                k=st.session_state.get("last_k", 0),
                max_tokens=st.session_state.get("last_max_tokens", 2000),
                model=st.session_state.get("last_model", ""),
                collection="FT+MD",
                search_config=search_config,
                temperature=st.session_state.get("last_temperature"),
                max_ctx=st.session_state.get("last_max_ctx"),
                provider=st.session_state.get("last_provider"),
            )
            with col_save:
                if st.button("💾 Save", use_container_width=True, key="q_save"):
                    try:
                        filepath = save_research_output(formatted_output)
                        st.success(f"Saved to {filepath}")
                    except Exception as e:
                        st.error(f"Save failed: {e}")
            with col_copy:
                if st.button("📋 Copy", use_container_width=True, key="q_copy"):
                    import streamlit.components.v1 as components
                    import base64
                    b64_content = base64.b64encode(formatted_output.encode()).decode()
                    copy_js = f"""
                    <script>
                        const content = atob("{b64_content}");
                        navigator.clipboard.writeText(content);
                    </script>
                    <p style="color: #16a34a; font-size: 14px;">✓ Copied to clipboard!</p>
                    """
                    components.html(copy_js, height=30)

    # Show context preview if available
    if st.session_state.get("ctx"):
        with st.expander("📄 Retrieved Context (preview)", expanded=False):
            ctx = st.session_state["ctx"]
            preview = ctx[:3000]
            suffix = "…\n[truncated]" if len(ctx) > 3000 else ""
            st.code(preview + suffix, language="text")

            # Show context stats
            st.caption(f"Total context length: {len(ctx):,} characters")

# ---------- Statistics ----------
elif panel == "Statistics":
    st.header("Weaviate Statistics")

    # Import the stats module (updated for dual-collection architecture)
    sys.path.insert(0, str(APP_ROOT / "statistics"))
    from weaviate_stats import get_all_stats, get_stats_dict, format_bytes

    # Collection names from environment
    METADATA_COLLECTION = os.getenv("WEAVIATE_CLASS_SCIAI_METADATA", "ClSciAI_Metadata")
    FULLTEXT_COLLECTION = os.getenv("WEAVIATE_CLASS_SCIAI_FULLTEXT", "ClSciAI_Fulltext")

    with st.expander("📊 Collection Statistics", expanded=True):
        # Refresh button
        col_header, col_refresh = st.columns([4, 1])
        with col_refresh:
            if st.button("🔄 Refresh", use_container_width=True, key="refresh_weav_stats"):
                st.rerun()

        try:
            # Get stats for all collections
            all_stats = get_all_stats()

            # Two-column layout for collections
            col_meta, col_full = st.columns(2)

            # Metadata Collection Card
            with col_meta:
                st.markdown("### 📄 Metadata Collection")
                meta = all_stats.get("metadata", {})
                if meta.get("exists"):
                    st.caption(f"Collection: **{meta['collection_name']}**")
                    m1, m2, m3 = st.columns(3)
                    with m1:
                        st.metric("Vectors", f"{meta['total_objects']:,}")
                    with m2:
                        if meta.get("storage"):
                            st.metric("Storage", meta['storage']['total_estimated_formatted'])
                    with m3:
                        st.metric("Replication", meta.get('replication_factor', 1))
                    st.caption("_ONE vector per paper (title + abstract + MeSH)_")
                    if meta.get('property_names'):
                        props = meta['property_names']
                        st.caption(f"Properties: {', '.join(props[:5])}{'...' if len(props) > 5 else ''}")
                else:
                    st.warning(f"Collection **{METADATA_COLLECTION}** not found")
                    st.caption("Run: `python metadata/metadata_vectorization.py --limit 25000`")

            # Fulltext Collection Card
            with col_full:
                st.markdown("### 📚 Fulltext Collection")
                full = all_stats.get("fulltext", {})
                if full.get("exists"):
                    st.caption(f"Collection: **{full['collection_name']}**")
                    f1, f2, f3 = st.columns(3)
                    with f1:
                        st.metric("Vectors", f"{full['total_objects']:,}")
                    with f2:
                        if full.get("storage"):
                            st.metric("Storage", full['storage']['total_estimated_formatted'])
                    with f3:
                        st.metric("Replication", full.get('replication_factor', 1))
                    st.caption("_MANY chunks per paper (fulltext content)_")
                    if full.get('property_names'):
                        props = full['property_names']
                        st.caption(f"Properties: {', '.join(props[:5])}{'...' if len(props) > 5 else ''}")
                else:
                    st.warning(f"Collection **{FULLTEXT_COLLECTION}** not found")
                    st.caption("Run: `python runner.py --stage upload`")

            # Legacy collection warning
            if all_stats.get("legacy") and all_stats["legacy"].get("exists"):
                st.warning(
                    f"⚠️ Legacy collection '{all_stats['legacy']['collection_name']}' "
                    f"still exists ({all_stats['legacy']['total_objects']:,} vectors). "
                    "Consider deleting it."
                )

            st.divider()

            # Combined Summary
            summary = all_stats.get("summary", {})
            st.markdown("### 📈 Combined Summary")

            s1, s2, s3, s4 = st.columns(4)
            with s1:
                st.metric("Total Vectors", f"{summary.get('total_vectors', 0):,}")
            with s2:
                st.metric("Total Storage", summary.get('total_storage_formatted', 'N/A'))
            with s3:
                st.metric("Vector Dimension", summary.get('vector_dimension', 768))
            with s4:
                st.metric("Collections", summary.get('collections_found', 0))

            # Technical Details
            with st.expander("🔍 Technical Details"):
                # Storage breakdown table
                st.markdown("#### Storage Breakdown")
                storage_data = []
                for coll_type in ["metadata", "fulltext"]:
                    coll = all_stats.get(coll_type, {})
                    if coll.get("exists") and coll.get("storage"):
                        storage = coll["storage"]
                        storage_data.append({
                            "Collection": coll["collection_name"],
                            "Vectors": f"{coll['total_objects']:,}",
                            "Vector Data": storage['vector_data_formatted'],
                            "Index": storage['index_overhead_formatted'],
                            "Metadata": storage['metadata_formatted'],
                            "Total": storage['total_estimated_formatted'],
                        })
                if storage_data:
                    st.table(storage_data)

                # Properties tabs
                st.markdown("#### Collection Properties")
                tabs = st.tabs(["Metadata Properties", "Fulltext Properties"])
                with tabs[0]:
                    meta = all_stats.get("metadata", {})
                    if meta.get("properties"):
                        for prop in meta["properties"]:
                            filterable = "🔍" if prop.get("filterable") else ""
                            searchable = "📝" if prop.get("searchable") else ""
                            st.markdown(f"- `{prop['name']}` ({prop.get('data_type', 'unknown')}) {filterable}{searchable}")
                    else:
                        st.caption("No properties found or collection doesn't exist")
                with tabs[1]:
                    full = all_stats.get("fulltext", {})
                    if full.get("properties"):
                        for prop in full["properties"]:
                            filterable = "🔍" if prop.get("filterable") else ""
                            searchable = "📝" if prop.get("searchable") else ""
                            st.markdown(f"- `{prop['name']}` ({prop.get('data_type', 'unknown')}) {filterable}{searchable}")
                    else:
                        st.caption("No properties found or collection doesn't exist")
                st.caption("🔍 = filterable, 📝 = searchable")

                # Raw JSON
                st.markdown("#### Raw Data")
                st.json(all_stats)

        except Exception as e:
            st.error(f"Failed to retrieve statistics: {e}")
            import traceback
            st.code(traceback.format_exc())

    with st.expander("Database Statistics (PostgreSQL)"):
        st.caption("Query database for ingestion pipeline statistics")

        if st.button("Get Database Stats", use_container_width=True):
            try:
                from store import db as dbh

                with dbh.connect() as conn:
                    with conn.cursor() as cur:
                        # Count papers
                        cur.execute("SELECT COUNT(*) FROM pubmed.papers")
                        paper_count = cur.fetchone()[0]

                        # Count chunks
                        cur.execute("SELECT COUNT(*) FROM ops.chunks")
                        chunk_count = cur.fetchone()[0]

                        # Count embeddings
                        cur.execute("SELECT COUNT(*) FROM ops.chunk_embeddings")
                        embedding_count = cur.fetchone()[0]

                        # Count synced chunks
                        cur.execute("SELECT COUNT(*) FROM ops.chunks WHERE weav_synced = TRUE")
                        synced_count = cur.fetchone()[0]

                        # Count fulltexts
                        cur.execute("SELECT COUNT(*) FROM docs.files")
                        fulltext_count = cur.fetchone()[0]

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric("Papers", f"{paper_count:,}")
                    st.metric("Chunks", f"{chunk_count:,}")

                with col2:
                    st.metric("Embeddings", f"{embedding_count:,}")
                    st.metric("Synced to Weaviate", f"{synced_count:,}")

                with col3:
                    st.metric("Fulltexts", f"{fulltext_count:,}")
                    if paper_count > 0:
                        coverage = (fulltext_count / paper_count) * 100
                        st.metric("Fulltext Coverage", f"{coverage:.1f}%")

            except Exception as e:
                st.error(f"Database query failed: {e}")
                st.code(str(e))

# ---------- Websites ----------
elif panel == "Websites":
    st.header("Website Monitoring")
    st.caption("Monitor configured websites for new research, news, and clinical trial updates")

    # Load websites config
    config_path = APP_ROOT / "acquisition/websites/pd_websites_config.json"

    def load_pd_config():
        if config_path.exists():
            with open(config_path, 'r') as f:
                return json.load(f)
        return {"websites": [], "settings": {}}

    def save_pd_config(config):
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)

    config = load_pd_config()

    # Website Monitoring Actions
    with st.expander("Run Website Monitoring Pipeline", expanded=True):
        col1, col2, col3 = st.columns(3)

        with col1:
            if st.button("Scrape Websites", use_container_width=True, help="Discover new articles from enabled websites"):
                rc, out = run([
                    PYTHON_BIN,
                    str(APP_ROOT / "acquisition/websites/scrape_websites.py")
                ])
                status(rc==0, "Website Scraping Complete", out)

        with col2:
            limit = st.number_input("Sync Limit", min_value=1, value=100, help="Max articles to process")
            if st.button("Fetch & Sync", use_container_width=True, help="Fetch fulltext and upload to Weaviate"):
                rc, out = run([
                    PYTHON_BIN,
                    str(APP_ROOT / "acquisition/websites/website_to_weaviate.py"),
                    "--limit", str(int(limit))
                ])
                status(rc==0, "Fulltext Sync Complete", out)

        with col3:
            if st.button("Run Full Pipeline", use_container_width=True, help="Scrape → Fetch → Sync"):
                # Step 1: Scrape websites
                rc1, out1 = run([
                    PYTHON_BIN,
                    str(APP_ROOT / "acquisition/websites/scrape_websites.py")
                ])

                # Step 2: Fetch and sync if scraping succeeded
                if rc1 == 0:
                    rc2, out2 = run([
                        PYTHON_BIN,
                        str(APP_ROOT / "acquisition/websites/website_to_weaviate.py"),
                        "--limit", "100"
                    ])
                    combined_out = f"STEP 1 - SCRAPING:\n{out1}\n\nSTEP 2 - FETCH & SYNC:\n{out2}"
                    status(rc2==0, "Full Pipeline Complete", combined_out)
                else:
                    status(False, "Scraping Failed", out1)

    st.divider()

    # Manage Websites
    with st.expander("Manage Monitored Websites", expanded=False):
        st.subheader("Monitored Sources")

        if not config.get("websites"):
            st.warning("No websites configured. Add websites below.")
        else:
            # Display websites in a table
            websites_df_data = []
            for idx, website in enumerate(config["websites"]):
                websites_df_data.append({
                    "Name": website["name"],
                    "Type": website["type"],
                    "Priority": website["priority"],
                    "Enabled": "✓" if website.get("enabled", True) else "✗",
                    "URL": website["url"]
                })

            if websites_df_data:
                import pandas as pd
                df = pd.DataFrame(websites_df_data)
                st.dataframe(df, use_container_width=True, hide_index=True)

                st.caption(f"Total: {len(config['websites'])} websites | "
                          f"Enabled: {sum(1 for w in config['websites'] if w.get('enabled', True))}")

        st.divider()
        st.subheader("Add New Website")

        with st.form("add_website"):
            new_name = st.text_input("Website Name", placeholder="e.g., Parkinson's News Daily")
            new_url = st.text_input("URL", placeholder="https://...")
            new_type = st.selectbox("Type", ["research", "news", "foundation", "clinical_trials"])
            new_priority = st.slider("Priority", 1, 10, 5, help="Higher = more important")

            submitted = st.form_submit_button("Add Website")
            if submitted:
                if new_name and new_url:
                    new_website = {
                        "name": new_name,
                        "url": new_url,
                        "type": new_type,
                        "priority": new_priority,
                        "enabled": True,
                        "verify_ssl": True,
                        "selectors": {
                            "articles": "article, .post, .news-item",
                            "title": "h1, h2, h3, .title",
                            "date": ".date, time",
                            "content": ".content, .excerpt, p",
                            "link": "a"
                        }
                    }
                    config["websites"].append(new_website)
                    save_pd_config(config)
                    st.success(f"Added {new_name}")
                    st.rerun()
                else:
                    st.error("Name and URL are required")

    st.divider()

    # View Recent Articles
    with st.expander("View Recent Articles", expanded=False):
        if st.button("Load Recent Articles", use_container_width=True):
            try:
                from store import db as dbh

                with dbh.connect() as conn:
                    with conn.cursor() as cur:
                        # Check if new schema exists
                        cur.execute("""
                            SELECT EXISTS (
                                SELECT FROM information_schema.tables
                                WHERE table_schema = 'website_monitoring'
                                AND table_name = 'articles'
                            )
                        """)
                        new_schema_exists = cur.fetchone()[0]

                        if new_schema_exists:
                            # Use new schema
                            cur.execute("""
                                SELECT
                                    w.name as website_name,
                                    a.title,
                                    a.url,
                                    a.publication_date,
                                    a.discovered_at,
                                    a.fulltext_fetched,
                                    a.fulltext_word_count,
                                    a.synced_to_weaviate
                                FROM website_monitoring.articles a
                                JOIN website_monitoring.websites w ON w.id = a.website_id
                                ORDER BY a.discovered_at DESC
                                LIMIT 50
                            """)
                            results = cur.fetchall()

                            if results:
                                st.subheader(f"Latest {len(results)} Articles")

                                for website_name, title, url, pub_date, discovered, has_fulltext, word_count, synced in results:
                                    with st.container():
                                        st.markdown(f"### [{title}]({url})")

                                        status_badges = []
                                        if has_fulltext:
                                            status_badges.append(f"✓ Fulltext ({word_count} words)")
                                        else:
                                            status_badges.append("⏳ Pending fulltext")

                                        if synced:
                                            status_badges.append("✓ In Weaviate")
                                        else:
                                            status_badges.append("⏳ Not synced")

                                        st.caption(f"Source: {website_name} | Published: {pub_date} | Discovered: {discovered}")
                                        st.caption(" | ".join(status_badges))
                                        st.divider()
                            else:
                                st.info("No articles found. Run 'Scrape Websites' first.")
                        else:
                            # Fallback to old schema
                            cur.execute("""
                                SELECT
                                    website_name,
                                    title,
                                    content_text,
                                    full_url,
                                    publication_date,
                                    scraped_at
                                FROM pd_monitoring.website_content
                                ORDER BY scraped_at DESC
                                LIMIT 50
                            """)
                            results = cur.fetchall()

                            if results:
                                st.warning("Using legacy schema. Run migration to use new architecture.")
                                st.subheader(f"Latest {len(results)} Articles (Legacy)")

                                for website_name, title, content, url, pub_date, scraped_at in results:
                                    with st.container():
                                        st.markdown(f"### [{title}]({url})")
                                        st.caption(f"Source: {website_name} | Published: {pub_date} | Scraped: {scraped_at}")
                                        if content:
                                            preview = content[:300] + "..." if len(content) > 300 else content
                                            st.text(preview)
                                        st.divider()
                            else:
                                st.info("No content found. Run scraping first.")

            except Exception as e:
                st.error(f"Failed to load articles: {e}")
                st.code(str(e))

    st.divider()

    # Weaviate Statistics
    with st.expander("Weaviate Collection Stats", expanded=False):
        if st.button("Get Collection Stats", use_container_width=True):
            try:
                import weaviate
                from weaviate.classes.query import Filter

                client = weaviate.connect_to_local()
                try:
                    collection_name = "ClSciAI_Misc"
                    
                    website_count = 0
                    upload_count = 0
                    total_count = 0

                    if client.collections.exists(collection_name):
                        coll = client.collections.get(collection_name)
                        
                        # Total count
                        agg = coll.aggregate.over_all(total_count=True)
                        total_count = agg.total_count
                        
                        # Website count
                        agg_web = coll.aggregate.over_all(
                            total_count=True,
                            filters=Filter.by_property("source").equal("website")
                        )
                        website_count = agg_web.total_count
                        
                        # Upload count
                        agg_upl = coll.aggregate.over_all(
                            total_count=True,
                            filters=Filter.by_property("source").equal("upload")
                        )
                        upload_count = agg_upl.total_count

                    if total_count == 0:
                        st.warning("No content in ClSciAI_Misc. Run 'Fetch & Sync' first.")
                    else:
                        # Display stats
                        col1, col2, col3 = st.columns(3)

                        with col1:
                            st.metric("Website Vectors", f"{website_count:,}")

                        with col2:
                            st.metric("Upload Vectors", f"{upload_count:,}")

                        with col3:
                            st.metric("Total Vectors", f"{total_count:,}")

                        # Estimate storage (768 dim * 4 bytes * count)
                        storage_bytes = total_count * 768 * 4
                        storage_mb = storage_bytes / (1024 * 1024)
                        st.caption(f"Collection: {collection_name} | Est. storage: {storage_mb:.1f} MB")

                finally:
                    client.close()

            except Exception as e:
                st.error(f"Failed to get stats: {e}")
                st.code(str(e))

# ---------- Uploads ----------
elif panel == "Uploads":
    st.header("Document Uploads")
    st.caption("Upload PDF, TXT, MD, HTML, or DOCX files for semantic search")

    # Upload Form
    with st.expander("Upload Document", expanded=True):
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=['pdf', 'txt', 'md', 'html', 'docx'],
            help="Supported formats: PDF, TXT, Markdown, HTML, DOCX"
        )

        if uploaded_file is not None:
            col1, col2 = st.columns(2)

            with col1:
                title = st.text_input("Title (optional)", value=uploaded_file.name.rsplit('.', 1)[0])
                author = st.text_input("Author (optional)")

            with col2:
                tags = st.text_input("Tags (optional)", placeholder="comma, separated, tags")
                user = st.text_input("Uploaded by", value="ui-user")

            if st.button("Process & Upload", use_container_width=True):
                # Save uploaded file temporarily
                import tempfile
                with tempfile.NamedTemporaryFile(delete=False, suffix=uploaded_file.name) as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_path = tmp_file.name

                try:
                    # Build command
                    cmd = [
                        PYTHON_BIN,
                        str(APP_ROOT / "acquisition/uploads/process_upload.py"),
                        tmp_path,
                        "--user", user,
                    ]
                    if title:
                        cmd.extend(["--title", title])
                    if author:
                        cmd.extend(["--author", author])
                    if tags:
                        cmd.extend(["--tags", tags])

                    rc, out = run(cmd)

                    if rc == 0 and "UPLOAD_SUCCESS" in out:
                        status(True, "Document uploaded successfully", out)

                        # Auto-sync to Weaviate
                        st.info("Syncing to Weaviate...")
                        rc2, out2 = run([
                            PYTHON_BIN,
                            str(APP_ROOT / "acquisition/uploads/uploads_to_weaviate.py"),
                            "--limit", "1000"
                        ])
                        if rc2 == 0:
                            st.success("Synced to Weaviate")
                        else:
                            st.warning("Upload succeeded but Weaviate sync failed. Run manual sync below.")
                    else:
                        status(False, "Upload failed", out)

                finally:
                    # Clean up temp file
                    import os as os_module
                    try:
                        os_module.unlink(tmp_path)
                    except:
                        pass

    st.divider()

    # Manual Sync
    with st.expander("Sync to Weaviate", expanded=False):
        st.caption("Manually sync uploaded documents to Weaviate vector database")

        col1, col2 = st.columns(2)

        with col1:
            if st.button("Sync All Uploads", use_container_width=True):
                rc, out = run([
                    PYTHON_BIN,
                    str(APP_ROOT / "acquisition/uploads/uploads_to_weaviate.py"),
                    "--limit", "10000"
                ])
                status(rc == 0, "Weaviate Sync Complete", out)

        with col2:
            if st.button("Create Weaviate Schema", use_container_width=True):
                rc, out = run([
                    PYTHON_BIN,
                    str(APP_ROOT / "acquisition/uploads/uploads_to_weaviate.py"),
                    "--create-schema-only"
                ])
                status(rc == 0, "Schema Created", out)

    st.divider()

    # View Uploaded Documents
    with st.expander("View Uploaded Documents", expanded=False):
        if st.button("Load Documents", use_container_width=True):
            try:
                from store import db as dbh

                with dbh.connect() as conn:
                    with conn.cursor() as cur:
                        cur.execute("""
                            SELECT
                                id,
                                title,
                                filename,
                                file_type,
                                word_count,
                                page_count,
                                uploaded_by,
                                uploaded_at,
                                metadata
                            FROM uploads.documents
                            ORDER BY uploaded_at DESC
                            LIMIT 50
                        """)
                        results = cur.fetchall()

                        if results:
                            st.subheader(f"Latest {len(results)} Documents")

                            for doc_id, title, filename, file_type, word_count, page_count, uploaded_by, uploaded_at, metadata in results:
                                with st.container():
                                    st.markdown(f"### {title or filename}")

                                    col1, col2, col3 = st.columns(3)
                                    with col1:
                                        st.caption(f"**Type:** {file_type.upper()}")
                                        st.caption(f"**Words:** {word_count:,}")
                                    with col2:
                                        if page_count:
                                            st.caption(f"**Pages:** {page_count}")
                                        st.caption(f"**Uploaded by:** {uploaded_by}")
                                    with col3:
                                        st.caption(f"**Date:** {uploaded_at}")

                                    # Show metadata
                                    if metadata:
                                        with st.expander("Metadata"):
                                            st.json(metadata)

                                    st.divider()
                        else:
                            st.info("No documents uploaded yet.")

            except Exception as e:
                st.error(f"Failed to load documents: {e}")
                st.code(str(e))

    st.divider()

    # Statistics
    with st.expander("Upload Statistics", expanded=False):
        if st.button("Get Stats", use_container_width=True):
            try:
                from store import db as dbh

                with dbh.connect() as conn:
                    with conn.cursor() as cur:
                        # Count documents
                        cur.execute("SELECT COUNT(*) FROM uploads.documents")
                        doc_count = cur.fetchone()[0]

                        # Count chunks
                        cur.execute("SELECT COUNT(*) FROM uploads.chunks")
                        chunk_count = cur.fetchone()[0]

                        # Count synced
                        cur.execute("SELECT COUNT(*) FROM uploads.weaviate_sync")
                        synced_count = cur.fetchone()[0]

                        # Total words
                        cur.execute("SELECT SUM(word_count) FROM uploads.documents")
                        total_words = cur.fetchone()[0] or 0

                        # By file type
                        cur.execute("""
                            SELECT file_type, COUNT(*) as cnt
                            FROM uploads.documents
                            GROUP BY file_type
                            ORDER BY cnt DESC
                        """)
                        type_counts = cur.fetchall()

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric("Documents", f"{doc_count:,}")
                    st.metric("Total Words", f"{total_words:,}")

                with col2:
                    st.metric("Chunks", f"{chunk_count:,}")
                    st.metric("Synced to Weaviate", f"{synced_count:,}")

                with col3:
                    st.caption("**By File Type:**")
                    for file_type, count in type_counts:
                        st.text(f"{file_type.upper()}: {count}")

            except Exception as e:
                st.error(f"Failed to get stats: {e}")
                st.code(str(e))
# ============================================================================
# PANEL: CLUSTER MAP
# ============================================================================
# Add to your app.py after other panels

elif panel == "Cluster Map":
    st.header("🗺️ Research Cluster Map")
    st.caption("Visualize the research landscape across all indexed papers")
    
    from research.analysis.cluster_pipeline import ClusterPipeline, ClusterConfig
    from store import db as dbh
    
    # Initialize pipeline (for reading existing data)
    config = ClusterConfig(
        weaviate_host=os.getenv("WEAVIATE_HOST", "localhost"),
        weaviate_port=int(os.getenv("WEAVIATE_PORT", "8080")),
    )
    pipeline = ClusterPipeline(db_module=dbh, config=config)
    
    # Check for existing clustering run
    current_run = pipeline.get_current_run()
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        if current_run:
            st.success(f"✓ Current clustering: {current_run['n_papers']:,} papers in {current_run['n_clusters']} clusters")
            st.caption(f"Algorithm: {current_run['algorithm']} | Created: {current_run['created_at']}")
        else:
            st.warning("No clustering data found. Run clustering first.")
    
    with col2:
        # Run new clustering
        with st.expander("⚙️ Run New Clustering"):
            st.caption("This will recompute clusters (may take several minutes)")
            
            algo = st.selectbox("Algorithm", ["hdbscan", "kmeans"])
            max_vectors = st.number_input("Max vectors", 5000, 100000, 30000, step=5000)
            
            if algo == "kmeans":
                n_clusters = st.slider("Number of clusters", 5, 50, 20)
            else:
                min_cluster_size = st.slider("Min cluster size", 10, 200, 50)
            
            if st.button("🚀 Run Clustering", type="primary"):
                try:
                    from rag.llm import LLMClient
                    
                    llm = LLMClient(provider="openai", model="gpt-4o-mini")
                    
                    run_config = ClusterConfig(
                        weaviate_host=os.getenv("WEAVIATE_HOST", "localhost"),
                        weaviate_port=int(os.getenv("WEAVIATE_PORT", "8080")),
                        algorithm=algo,
                        max_vectors=max_vectors,
                        kmeans_n_clusters=n_clusters if algo == "kmeans" else 20,
                        hdbscan_min_cluster_size=min_cluster_size if algo == "hdbscan" else 50,
                    )
                    
                    run_pipeline = ClusterPipeline(dbh, llm, run_config)
                    
                    progress_bar = st.progress(0, text="Starting...")
                    status_text = st.empty()
                    
                    steps = {"export": 0.2, "reduce": 0.4, "cluster": 0.6, "label": 0.8, "store": 0.9, "complete": 1.0}
                    
                    def update_progress(step, msg):
                        progress_bar.progress(steps.get(step, 0.5), text=msg)
                        status_text.text(msg)
                    
                    run_id = run_pipeline.run(progress_callback=update_progress)
                    
                    st.success(f"✓ Clustering complete! Run ID: {run_id}")
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"Clustering failed: {e}")
                    import traceback
                    st.code(traceback.format_exc())
    
    st.divider()
    
    # Display visualization
    if current_run:
        st.subheader("📊 Cluster Visualization")
        
        try:
            df = pipeline.get_visualization_data()
            
            if df is not None and len(df) > 0:
                import plotly.express as px
                
                # Create scatter plot
                fig = px.scatter(
                    df,
                    x="x",
                    y="y",
                    color="cluster_label",
                    hover_data=["pmid", "title"],
                    title=f"Research Clusters ({len(df):,} papers)",
                    labels={"x": "UMAP 1", "y": "UMAP 2", "cluster_label": "Cluster"},
                )
                
                fig.update_layout(
                    height=600,
                    legend=dict(orientation="h", yanchor="bottom", y=-0.3),
                )
                fig.update_traces(marker=dict(size=4, opacity=0.7))
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Cluster summary table
                st.subheader("📋 Cluster Summary")
                clusters = pipeline.get_cluster_summary()
                
                if clusters:
                    import pandas as pd
                    cluster_df = pd.DataFrame(clusters)
                    cluster_df = cluster_df[cluster_df["cluster_num"] != -1]  # Hide unclustered
                    cluster_df = cluster_df.sort_values("paper_count", ascending=False)
                    
                    st.dataframe(
                        cluster_df[["label", "paper_count"]].rename(
                            columns={"label": "Cluster", "paper_count": "Papers"}
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )
                
                # Allow exploring specific cluster
                st.subheader("🔍 Explore Cluster")
                cluster_options = [c["label"] for c in clusters if c["cluster_num"] != -1]
                
                if cluster_options:
                    selected_cluster = st.selectbox("Select cluster to explore", cluster_options)
                    
                    cluster_papers = df[df["cluster_label"] == selected_cluster].head(20)
                    
                    st.caption(f"Sample papers from '{selected_cluster}':")
                    for _, row in cluster_papers.iterrows():
                        with st.container():
                            st.markdown(f"**PMID {row['pmid']}**: {row['title'][:200]}...")
            else:
                st.warning("No visualization data available")
                
        except Exception as e:
            st.error(f"Error loading visualization: {e}")
            import traceback
            st.code(traceback.format_exc())


# ============================================================================
# PANEL: MESH ANALYSIS
# ============================================================================

elif panel == "MeSH Analysis":
    st.header("🏷️ MeSH Term Analysis")
    st.caption("Explore research clusters based on Medical Subject Headings")
    
    from store import db as dbh
    
    # Excluded generic MeSH terms
    EXCLUDED_MESH = {
        'Humans', 'Male', 'Female', 'Animals', 'Middle Aged', 
        'Aged', 'Adult', 'Mice', 'Brain', 'Parkinson Disease',
        'Rats', 'Young Adult', 'Adolescent', 'Child', 'Infant',
        'Aged, 80 and over', 'Treatment Outcome', 'Risk Factors',
        'Time Factors', 'Retrospective Studies', 'Prospective Studies',
        'Cross-Sectional Studies', 'Cohort Studies', 'Case-Control Studies',
    }
    
    # ========== TAB LAYOUT ==========
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📊 Top MeSH Terms", 
        "🔍 Single Term", 
        "🔗 Term Pairs", 
        "🔺 Term Triplets",
        "🌐 Co-occurrence",
        "🏷️ Qualifiers"
    ])
    
    # ========== TAB 1: TOP MESH TERMS ==========
    with tab1:
        st.subheader("Most Frequent MeSH Descriptors")
        st.caption("Excluding generic terms like Humans, Male, Female, Animals, etc.")
        
        col1, col2 = st.columns([1, 3])
        with col1:
            top_n = st.slider("Show top N terms", 20, 200, 50)
            include_qualifiers = st.checkbox("Include qualifiers", value=False)
        
        if st.button("📊 Load Top MeSH Terms", key="load_mesh"):
            with st.spinner("Querying MeSH terms..."):
                try:
                    with dbh.connect() as conn:
                        with conn.cursor() as cur:
                            # Build exclusion clause
                            excl_placeholders = ",".join(["%s"] * len(EXCLUDED_MESH))
                            
                            if include_qualifiers:
                                cur.execute(f"""
                                    SELECT 
                                        descriptor,
                                        qualifier,
                                        COUNT(DISTINCT pmid) as paper_count
                                    FROM pubmed.mesh
                                    WHERE descriptor NOT IN ({excl_placeholders})
                                    GROUP BY descriptor, qualifier
                                    ORDER BY paper_count DESC
                                    LIMIT %s
                                """, list(EXCLUDED_MESH) + [top_n])
                                
                                columns = ["Descriptor", "Qualifier", "Papers"]
                            else:
                                cur.execute(f"""
                                    SELECT 
                                        descriptor,
                                        COUNT(DISTINCT pmid) as paper_count
                                    FROM pubmed.mesh
                                    WHERE descriptor NOT IN ({excl_placeholders})
                                    GROUP BY descriptor
                                    ORDER BY paper_count DESC
                                    LIMIT %s
                                """, list(EXCLUDED_MESH) + [top_n])
                                
                                columns = ["Descriptor", "Papers"]
                            
                            rows = cur.fetchall()
                            
                    if rows:
                        import pandas as pd
                        df = pd.DataFrame(rows, columns=columns)
                        st.dataframe(df, use_container_width=True, hide_index=True)
                        
                        # Store for selection in other tabs
                        st.session_state["mesh_terms_list"] = df["Descriptor"].tolist()
                    else:
                        st.warning("No MeSH terms found")
                        
                except Exception as e:
                    st.error(f"Error: {e}")
    
    # ========== TAB 2: SINGLE TERM PAPERS ==========
    with tab2:
        st.subheader("Papers with Specific MeSH Term")
        
        # Get available terms
        mesh_options = st.session_state.get("mesh_terms_list", [])
        
        col1, col2 = st.columns(2)
        with col1:
            if mesh_options:
                term1 = st.selectbox("Select MeSH descriptor", mesh_options, key="term1_select")
            else:
                term1 = st.text_input("Enter MeSH descriptor", placeholder="e.g., alpha-Synuclein", key="term1_input")
        
        with col2:
            qualifier1 = st.text_input("Qualifier (optional)", placeholder="e.g., genetics, drug therapy", key="qual1")
            max_papers = st.slider("Max papers to show", 10, 200, 50, key="max1")
        
        if st.button("🔍 Find Papers", key="find_single"):
            if term1:
                with st.spinner("Searching..."):
                    try:
                        with dbh.connect() as conn:
                            with conn.cursor() as cur:
                                if qualifier1:
                                    cur.execute("""
                                        SELECT m.pmid, p.title, p.year, p.journal
                                        FROM pubmed.mesh m
                                        JOIN pubmed.papers p ON m.pmid = p.pmid
                                        WHERE m.descriptor = %s AND m.qualifier = %s
                                        ORDER BY p.year DESC
                                        LIMIT %s
                                    """, (term1, qualifier1, max_papers))
                                else:
                                    cur.execute("""
                                        SELECT m.pmid, p.title, p.year, p.journal
                                        FROM pubmed.mesh m
                                        JOIN pubmed.papers p ON m.pmid = p.pmid
                                        WHERE m.descriptor = %s
                                        ORDER BY p.year DESC
                                        LIMIT %s
                                    """, (term1, max_papers))
                                
                                rows = cur.fetchall()
                        
                        if rows:
                            st.success(f"Found {len(rows)} papers with '{term1}'" + (f" / {qualifier1}" if qualifier1 else ""))
                            
                            for pmid, title, year, journal in rows:
                                pubmed_link = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
                                st.markdown(f"**{year}** | [{title[:100]}...]({pubmed_link}) — *{journal}*")
                        else:
                            st.warning("No papers found")
                            
                    except Exception as e:
                        st.error(f"Error: {e}")
    
    # ========== TAB 3: TERM PAIRS ==========
    with tab3:
        st.subheader("Papers Sharing Two MeSH Terms")
        st.caption("Find papers at the intersection of two research areas")
        
        mesh_options = st.session_state.get("mesh_terms_list", [])
        
        col1, col2 = st.columns(2)
        with col1:
            if mesh_options:
                term_a = st.selectbox("First MeSH term", mesh_options, key="term_a")
            else:
                term_a = st.text_input("First MeSH term", key="term_a_input")
        
        with col2:
            if mesh_options:
                term_b = st.selectbox("Second MeSH term", mesh_options, key="term_b")
            else:
                term_b = st.text_input("Second MeSH term", key="term_b_input")
        
        max_papers_2 = st.slider("Max papers", 10, 200, 50, key="max2")
        
        if st.button("🔗 Find Intersection", key="find_pairs"):
            if term_a and term_b and term_a != term_b:
                with st.spinner("Finding papers with both terms..."):
                    try:
                        with dbh.connect() as conn:
                            with conn.cursor() as cur:
                                cur.execute("""
                                    SELECT m1.pmid, p.title, p.year, p.journal
                                    FROM pubmed.mesh m1
                                    JOIN pubmed.mesh m2 ON m1.pmid = m2.pmid
                                    JOIN pubmed.papers p ON m1.pmid = p.pmid
                                    WHERE m1.descriptor = %s 
                                      AND m2.descriptor = %s
                                    ORDER BY p.year DESC
                                    LIMIT %s
                                """, (term_a, term_b, max_papers_2))
                                
                                rows = cur.fetchall()
                        
                        if rows:
                            st.success(f"Found {len(rows)} papers with BOTH '{term_a}' AND '{term_b}'")
                            
                            for pmid, title, year, journal in rows:
                                pubmed_link = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
                                st.markdown(f"**{year}** | [{title[:100]}...]({pubmed_link}) — *{journal}*")
                        else:
                            st.warning(f"No papers found with both terms")
                            
                    except Exception as e:
                        st.error(f"Error: {e}")
            else:
                st.warning("Please select two different terms")
    
    # ========== TAB 4: TERM TRIPLETS ==========
    with tab4:
        st.subheader("Papers Sharing Three MeSH Terms")
        st.caption("Highly focused intersection - fewer but more specific papers")
        
        mesh_options = st.session_state.get("mesh_terms_list", [])
        
        col1, col2, col3 = st.columns(3)
        with col1:
            if mesh_options:
                term_x = st.selectbox("First term", mesh_options, key="term_x")
            else:
                term_x = st.text_input("First term", key="term_x_input")
        
        with col2:
            if mesh_options:
                term_y = st.selectbox("Second term", mesh_options, key="term_y")
            else:
                term_y = st.text_input("Second term", key="term_y_input")
        
        with col3:
            if mesh_options:
                term_z = st.selectbox("Third term", mesh_options, key="term_z")
            else:
                term_z = st.text_input("Third term", key="term_z_input")
        
        max_papers_3 = st.slider("Max papers", 10, 200, 50, key="max3")
        
        if st.button("🔺 Find Triple Intersection", key="find_triplets"):
            terms = [term_x, term_y, term_z]
            if len(set(terms)) == 3:  # All different
                with st.spinner("Finding papers with all three terms..."):
                    try:
                        with dbh.connect() as conn:
                            with conn.cursor() as cur:
                                cur.execute("""
                                    SELECT m1.pmid, p.title, p.year, p.journal
                                    FROM pubmed.mesh m1
                                    JOIN pubmed.mesh m2 ON m1.pmid = m2.pmid
                                    JOIN pubmed.mesh m3 ON m1.pmid = m3.pmid
                                    JOIN pubmed.papers p ON m1.pmid = p.pmid
                                    WHERE m1.descriptor = %s 
                                      AND m2.descriptor = %s
                                      AND m3.descriptor = %s
                                    ORDER BY p.year DESC
                                    LIMIT %s
                                """, (term_x, term_y, term_z, max_papers_3))
                                
                                rows = cur.fetchall()
                        
                        if rows:
                            st.success(f"Found {len(rows)} papers with ALL THREE terms")
                            st.info(f"'{term_x}' ∩ '{term_y}' ∩ '{term_z}'")
                            
                            for pmid, title, year, journal in rows:
                                pubmed_link = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
                                st.markdown(f"**{year}** | [{title[:100]}...]({pubmed_link}) — *{journal}*")
                        else:
                            st.warning("No papers found with all three terms")
                            
                    except Exception as e:
                        st.error(f"Error: {e}")
            else:
                st.warning("Please select three different terms")
    
    # ========== TAB 5: CO-OCCURRENCE ANALYSIS ==========
    with tab5:
        st.subheader("MeSH Co-occurrence Discovery")
        st.caption("Find which MeSH terms frequently appear together")
        
        col1, col2 = st.columns(2)
        with col1:
            analysis_type = st.radio(
                "Analysis type",
                ["Top co-occurring pairs", "Co-occurrences for specific term"],
                key="cooc_type"
            )
        
        with col2:
            top_pairs = st.slider("Number of results", 20, 100, 50, key="top_pairs")
            min_cooc = st.slider("Minimum co-occurrences", 5, 100, 10, key="min_cooc")
        
        if analysis_type == "Top co-occurring pairs":
            if st.button("🌐 Find Top Co-occurring Pairs", key="find_cooc"):
                with st.spinner("Analyzing co-occurrences (this may take a moment)..."):
                    try:
                        with dbh.connect() as conn:
                            with conn.cursor() as cur:
                                # Build exclusion clause
                                excl_list = list(EXCLUDED_MESH)
                                excl_placeholders = ",".join(["%s"] * len(excl_list))
                                
                                cur.execute(f"""
                                    SELECT 
                                        m1.descriptor as term1,
                                        m2.descriptor as term2,
                                        COUNT(DISTINCT m1.pmid) as co_occurrences
                                    FROM pubmed.mesh m1
                                    JOIN pubmed.mesh m2 ON m1.pmid = m2.pmid 
                                        AND m1.descriptor < m2.descriptor
                                    WHERE m1.descriptor NOT IN ({excl_placeholders})
                                      AND m2.descriptor NOT IN ({excl_placeholders})
                                    GROUP BY m1.descriptor, m2.descriptor
                                    HAVING COUNT(DISTINCT m1.pmid) >= %s
                                    ORDER BY co_occurrences DESC
                                    LIMIT %s
                                """, excl_list + excl_list + [min_cooc, top_pairs])
                                
                                rows = cur.fetchall()
                        
                        if rows:
                            st.success(f"Found {len(rows)} significant MeSH term pairs")
                            
                            import pandas as pd
                            df = pd.DataFrame(rows, columns=["Term 1", "Term 2", "Co-occurrences"])
                            st.dataframe(df, use_container_width=True, hide_index=True)
                            
                            # Visualize as network (optional)
                            with st.expander("📈 View as Bar Chart"):
                                df["Pair"] = df["Term 1"] + " + " + df["Term 2"]
                                st.bar_chart(df.set_index("Pair")["Co-occurrences"].head(20))
                        else:
                            st.warning("No co-occurrences found with current filters")
                            
                    except Exception as e:
                        st.error(f"Error: {e}")
                        import traceback
                        st.code(traceback.format_exc())
        
        else:  # Co-occurrences for specific term
            mesh_options = st.session_state.get("mesh_terms_list", [])
            
            if mesh_options:
                focus_term = st.selectbox("Select focus term", mesh_options, key="focus_term")
            else:
                focus_term = st.text_input("Enter focus term", key="focus_term_input")
            
            if st.button("🔍 Find Co-occurring Terms", key="find_term_cooc"):
                if focus_term:
                    with st.spinner(f"Finding terms that co-occur with '{focus_term}'..."):
                        try:
                            with dbh.connect() as conn:
                                with conn.cursor() as cur:
                                    excl_list = list(EXCLUDED_MESH)
                                    excl_placeholders = ",".join(["%s"] * len(excl_list))
                                    
                                    cur.execute(f"""
                                        SELECT 
                                            m2.descriptor as co_term,
                                            COUNT(DISTINCT m1.pmid) as co_occurrences
                                        FROM pubmed.mesh m1
                                        JOIN pubmed.mesh m2 ON m1.pmid = m2.pmid 
                                            AND m1.descriptor != m2.descriptor
                                        WHERE m1.descriptor = %s
                                          AND m2.descriptor NOT IN ({excl_placeholders})
                                        GROUP BY m2.descriptor
                                        HAVING COUNT(DISTINCT m1.pmid) >= %s
                                        ORDER BY co_occurrences DESC
                                        LIMIT %s
                                    """, [focus_term] + excl_list + [min_cooc, top_pairs])
                                    
                                    rows = cur.fetchall()
                            
                            if rows:
                                st.success(f"Found {len(rows)} terms that co-occur with '{focus_term}'")
                                
                                import pandas as pd
                                df = pd.DataFrame(rows, columns=["Co-occurring Term", "Papers Together"])
                                st.dataframe(df, use_container_width=True, hide_index=True)
                                
                                # Show as chart
                                st.bar_chart(df.set_index("Co-occurring Term")["Papers Together"].head(20))
                            else:
                                st.warning(f"No significant co-occurrences found for '{focus_term}'")
                                
                        except Exception as e:
                            st.error(f"Error: {e}")
    
    # ========== TAB 6: QUALIFIER ANALYSIS ==========
    with tab6:
        st.subheader("Descriptor-Qualifier Analysis")
        st.caption("Explore how research is categorized by MeSH qualifiers")
        st.info("Qualifiers add specificity: 'Dopamine/metabolism' vs 'Dopamine/pharmacology'")
        
        mesh_options = st.session_state.get("mesh_terms_list", [])
        
        col1, col2 = st.columns(2)
        with col1:
            if mesh_options:
                desc_focus = st.selectbox("Select Descriptor", mesh_options, key="desc_focus")
            else:
                desc_focus = st.text_input("Enter Descriptor", placeholder="e.g., Dopamine", key="desc_focus_input")
        
        with col2:
            show_papers = st.checkbox("Show papers for selected qualifier", value=False)
        
        if st.button("📊 Show Qualifier Breakdown", key="show_quals"):
            if desc_focus:
                with st.spinner(f"Analyzing qualifiers for '{desc_focus}'..."):
                    try:
                        with dbh.connect() as conn:
                            with conn.cursor() as cur:
                                cur.execute("""
                                    SELECT 
                                        COALESCE(qualifier, '(no qualifier)') as qualifier,
                                        COUNT(DISTINCT pmid) as paper_count
                                    FROM pubmed.mesh
                                    WHERE descriptor = %s
                                    GROUP BY qualifier
                                    ORDER BY paper_count DESC
                                """, (desc_focus,))
                                
                                rows = cur.fetchall()
                        
                        if rows:
                            st.success(f"Found {len(rows)} qualifier categories for '{desc_focus}'")
                            
                            import pandas as pd
                            df = pd.DataFrame(rows, columns=["Qualifier", "Papers"])
                            
                            # Display as table
                            st.dataframe(df, use_container_width=True, hide_index=True)
                            
                            # Pie chart
                            with st.expander("📈 View Distribution"):
                                import plotly.express as px
                                fig = px.pie(df.head(10), values='Papers', names='Qualifier', 
                                            title=f"Qualifier distribution for '{desc_focus}'")
                                st.plotly_chart(fig, use_container_width=True)
                            
                            # Store for paper lookup
                            st.session_state["qualifier_options"] = df["Qualifier"].tolist()
                            st.session_state["current_descriptor"] = desc_focus
                        else:
                            st.warning(f"No qualifiers found for '{desc_focus}'")
                            
                    except Exception as e:
                        st.error(f"Error: {e}")
        
        # Show papers for specific descriptor-qualifier pair
        if show_papers:
            st.divider()
            st.subheader("Papers for Descriptor-Qualifier Pair")
            
            qual_options = st.session_state.get("qualifier_options", [])
            current_desc = st.session_state.get("current_descriptor", "")
            
            if qual_options and current_desc:
                selected_qual = st.selectbox("Select Qualifier", qual_options, key="selected_qual")
                max_qual_papers = st.slider("Max papers", 10, 100, 30, key="max_qual_papers")
                
                if st.button("🔍 Find Papers", key="find_qual_papers"):
                    with st.spinner("Searching..."):
                        try:
                            with dbh.connect() as conn:
                                with conn.cursor() as cur:
                                    if selected_qual == "(no qualifier)":
                                        cur.execute("""
                                            SELECT m.pmid, p.title, p.year, p.journal
                                            FROM pubmed.mesh m
                                            JOIN pubmed.papers p ON m.pmid = p.pmid
                                            WHERE m.descriptor = %s 
                                              AND (m.qualifier IS NULL OR m.qualifier = '')
                                            ORDER BY p.year DESC
                                            LIMIT %s
                                        """, (current_desc, max_qual_papers))
                                    else:
                                        cur.execute("""
                                            SELECT m.pmid, p.title, p.year, p.journal
                                            FROM pubmed.mesh m
                                            JOIN pubmed.papers p ON m.pmid = p.pmid
                                            WHERE m.descriptor = %s AND m.qualifier = %s
                                            ORDER BY p.year DESC
                                            LIMIT %s
                                        """, (current_desc, selected_qual, max_qual_papers))
                                    
                                    rows = cur.fetchall()
                            
                            if rows:
                                st.success(f"Found {len(rows)} papers for '{current_desc}/{selected_qual}'")
                                
                                for pmid, title, year, journal in rows:
                                    pubmed_link = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
                                    st.markdown(f"**{year}** | [{title[:80]}...]({pubmed_link}) — *{journal}*")
                            else:
                                st.warning("No papers found")
                                
                        except Exception as e:
                            st.error(f"Error: {e}")
            else:
                st.caption("First load qualifiers for a descriptor above")
    
    # ========== SIDEBAR: QUICK STATS ==========
    st.sidebar.markdown("---")
    st.sidebar.subheader("📈 MeSH Stats")
    
    if st.sidebar.button("Load Stats"):
        try:
            with dbh.connect() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT COUNT(DISTINCT descriptor) FROM pubmed.mesh")
                    n_descriptors = cur.fetchone()[0]
                    
                    cur.execute("SELECT COUNT(DISTINCT pmid) FROM pubmed.mesh")
                    n_papers = cur.fetchone()[0]
                    
                    cur.execute("SELECT COUNT(*) FROM pubmed.mesh WHERE qualifier IS NOT NULL AND qualifier != ''")
                    n_with_qual = cur.fetchone()[0]
            
            st.sidebar.metric("Unique Descriptors", f"{n_descriptors:,}")
            st.sidebar.metric("Papers with MeSH", f"{n_papers:,}")
            st.sidebar.metric("With Qualifiers", f"{n_with_qual:,}")

        except Exception as e:
            st.sidebar.error(f"Error: {e}")

# ---------- Bibliometrics (v0.9) ----------
elif panel == "Bibliometrics":
    from store import db as dbh
    import pandas as pd

    st.header("📊 Bibliometrics")
    st.caption("Analyze publication patterns, authors, and research trends (PostgreSQL direct, no LLM)")

    # ========== INPUT SECTION ==========
    st.subheader("Input")

    input_mode = st.radio(
        "Data Source",
        ["From Research Panel", "Custom Query"],
        horizontal=True,
        key="biblio_input_mode"
    )

    if input_mode == "From Research Panel":
        pmids = st.session_state.get('selected_pmids', [])
        if pmids:
            st.success(f"Loaded {len(pmids)} PMIDs from Research panel")
            pmid_input = st.text_area("PMIDs", value=", ".join(str(p) for p in pmids), height=100, key="biblio_pmids")
        else:
            st.warning("No PMIDs from Research panel. Run a search first or enter PMIDs below.")
            pmid_input = st.text_area("Enter PMIDs (comma-separated)", height=100, key="biblio_pmids_manual")
    else:
        pmid_input = st.text_area("Enter PMIDs (comma-separated)", height=100, key="biblio_pmids_custom")

    # Parse PMIDs
    if pmid_input:
        pmids = [p.strip() for p in pmid_input.replace('\n', ',').split(',') if p.strip()]
    else:
        pmids = []

    st.divider()

    # ========== ANALYSIS TABS ==========
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "👥 Authors",
        "🤝 Co-authorship",
        "📰 Journals",
        "📅 Timeline",
        "🏷️ MeSH Terms"
    ])

    with tab1:
        st.subheader("Author Analysis")

        col1, col2 = st.columns(2)
        with col1:
            author_limit = st.slider("Top N authors", 10, 100, 20, key="author_limit")

        if st.button("Analyze Authors", key="btn_authors"):
            if not pmids:
                st.warning("Enter PMIDs first")
            else:
                with st.spinner("Analyzing..."):
                    placeholders = ",".join(["%s"] * len(pmids))

                    sql = f"""
                        SELECT
                            COALESCE(a.last_name || ' ' || a.fore_name, a.full_name) as author_name,
                            COUNT(DISTINCT au.pmid) as paper_count,
                            MIN(p.year) as first_year,
                            MAX(p.year) as last_year
                        FROM pubmed.authorships au
                        JOIN pubmed.authors a ON a.author_id = au.author_id
                        JOIN pubmed.papers p ON p.pmid = au.pmid
                        WHERE au.pmid IN ({placeholders})
                        GROUP BY a.author_id, a.last_name, a.fore_name, a.full_name
                        ORDER BY paper_count DESC
                        LIMIT %s
                    """

                    try:
                        with dbh.connect() as conn:
                            with conn.cursor() as cur:
                                cur.execute(sql, pmids + [author_limit])
                                rows = cur.fetchall()

                        if rows:
                            df = pd.DataFrame(rows, columns=["Author", "Papers", "First Year", "Last Year"])
                            st.dataframe(df, use_container_width=True, hide_index=True)

                            # Bar chart
                            st.bar_chart(df.set_index("Author")["Papers"].head(20))
                        else:
                            st.info("No author data found")
                    except Exception as e:
                        st.error(f"Error: {e}")

    with tab2:
        st.subheader("Co-authorship Analysis")

        analysis_type = st.selectbox(
            "Analysis type",
            ["Author pairs", "Author triplets"],
            key="coauth_type"
        )

        min_collabs = st.slider("Min collaborations", 2, 20, 3, key="min_collabs")

        if st.button("Find Co-authors", key="btn_coauth"):
            if not pmids:
                st.warning("Enter PMIDs first")
            else:
                with st.spinner("Analyzing co-authorships..."):
                    placeholders = ",".join(["%s"] * len(pmids))

                    if analysis_type == "Author pairs":
                        sql = f"""
                            WITH paper_authors AS (
                                SELECT
                                    au.pmid,
                                    COALESCE(a.last_name || ' ' || a.fore_name, a.full_name) as author_name
                                FROM pubmed.authorships au
                                JOIN pubmed.authors a ON a.author_id = au.author_id
                                WHERE au.pmid IN ({placeholders})
                            )
                            SELECT
                                pa1.author_name as author1,
                                pa2.author_name as author2,
                                COUNT(DISTINCT pa1.pmid) as collaborations
                            FROM paper_authors pa1
                            JOIN paper_authors pa2 ON pa1.pmid = pa2.pmid
                                AND pa1.author_name < pa2.author_name
                            GROUP BY pa1.author_name, pa2.author_name
                            HAVING COUNT(DISTINCT pa1.pmid) >= %s
                            ORDER BY collaborations DESC
                            LIMIT 50
                        """
                        params = pmids + [min_collabs]
                        columns = ["Author 1", "Author 2", "Papers Together"]
                    else:
                        sql = f"""
                            WITH paper_authors AS (
                                SELECT
                                    au.pmid,
                                    COALESCE(a.last_name || ' ' || a.fore_name, a.full_name) as author_name
                                FROM pubmed.authorships au
                                JOIN pubmed.authors a ON a.author_id = au.author_id
                                WHERE au.pmid IN ({placeholders})
                            )
                            SELECT
                                pa1.author_name as author1,
                                pa2.author_name as author2,
                                pa3.author_name as author3,
                                COUNT(DISTINCT pa1.pmid) as collaborations
                            FROM paper_authors pa1
                            JOIN paper_authors pa2 ON pa1.pmid = pa2.pmid
                                AND pa1.author_name < pa2.author_name
                            JOIN paper_authors pa3 ON pa1.pmid = pa3.pmid
                                AND pa2.author_name < pa3.author_name
                            GROUP BY pa1.author_name, pa2.author_name, pa3.author_name
                            HAVING COUNT(DISTINCT pa1.pmid) >= %s
                            ORDER BY collaborations DESC
                            LIMIT 50
                        """
                        params = pmids + [min_collabs]
                        columns = ["Author 1", "Author 2", "Author 3", "Papers Together"]

                    try:
                        with dbh.connect() as conn:
                            with conn.cursor() as cur:
                                cur.execute(sql, params)
                                rows = cur.fetchall()

                        if rows:
                            df = pd.DataFrame(rows, columns=columns)
                            st.dataframe(df, use_container_width=True, hide_index=True)
                        else:
                            st.info(f"No {analysis_type.lower()} found with >= {min_collabs} collaborations")
                    except Exception as e:
                        st.error(f"Error: {e}")

    with tab3:
        st.subheader("Journal Distribution")

        if st.button("Analyze Journals", key="btn_journals"):
            if not pmids:
                st.warning("Enter PMIDs first")
            else:
                with st.spinner("Analyzing..."):
                    placeholders = ",".join(["%s"] * len(pmids))

                    sql = f"""
                        SELECT
                            journal,
                            COUNT(*) as paper_count,
                            MIN(year) as earliest,
                            MAX(year) as latest
                        FROM pubmed.papers
                        WHERE pmid IN ({placeholders})
                        GROUP BY journal
                        ORDER BY paper_count DESC
                        LIMIT 30
                    """

                    try:
                        with dbh.connect() as conn:
                            with conn.cursor() as cur:
                                cur.execute(sql, pmids)
                                rows = cur.fetchall()

                        if rows:
                            df = pd.DataFrame(rows, columns=["Journal", "Papers", "Earliest", "Latest"])
                            st.dataframe(df, use_container_width=True, hide_index=True)

                            # Bar chart for top 15
                            st.bar_chart(df.set_index("Journal")["Papers"].head(15))
                        else:
                            st.info("No journal data found")
                    except Exception as e:
                        st.error(f"Error: {e}")

    with tab4:
        st.subheader("Publication Timeline")

        if st.button("Show Timeline", key="btn_timeline"):
            if not pmids:
                st.warning("Enter PMIDs first")
            else:
                with st.spinner("Analyzing..."):
                    placeholders = ",".join(["%s"] * len(pmids))

                    sql = f"""
                        SELECT
                            year,
                            COUNT(*) as paper_count
                        FROM pubmed.papers
                        WHERE pmid IN ({placeholders})
                          AND year IS NOT NULL
                        GROUP BY year
                        ORDER BY year
                    """

                    try:
                        with dbh.connect() as conn:
                            with conn.cursor() as cur:
                                cur.execute(sql, pmids)
                                rows = cur.fetchall()

                        if rows:
                            df = pd.DataFrame(rows, columns=["Year", "Papers"])
                            st.line_chart(df.set_index("Year"))
                            st.dataframe(df, use_container_width=True, hide_index=True)
                        else:
                            st.info("No timeline data found")
                    except Exception as e:
                        st.error(f"Error: {e}")

    with tab5:
        st.subheader("MeSH Term Analysis")
        st.caption("Analyze MeSH terms for selected papers")

        mesh_limit = st.slider("Top N terms", 10, 100, 30, key="mesh_limit")

        if st.button("Analyze MeSH Terms", key="btn_mesh"):
            if not pmids:
                st.warning("Enter PMIDs first")
            else:
                with st.spinner("Analyzing MeSH terms..."):
                    placeholders = ",".join(["%s"] * len(pmids))

                    # Exclude demographic/generic terms
                    excluded = [
                        'Humans', 'Animals', 'Male', 'Female', 'Adult', 'Aged',
                        'Middle Aged', 'Rats', 'Mice', 'Young Adult', 'Adolescent'
                    ]
                    excl_placeholders = ",".join(["%s"] * len(excluded))

                    sql = f"""
                        SELECT
                            descriptor,
                            COUNT(DISTINCT pmid) as paper_count
                        FROM pubmed.mesh
                        WHERE pmid IN ({placeholders})
                          AND descriptor NOT IN ({excl_placeholders})
                        GROUP BY descriptor
                        ORDER BY paper_count DESC
                        LIMIT %s
                    """

                    try:
                        with dbh.connect() as conn:
                            with conn.cursor() as cur:
                                cur.execute(sql, pmids + excluded + [mesh_limit])
                                rows = cur.fetchall()

                        if rows:
                            df = pd.DataFrame(rows, columns=["MeSH Term", "Papers"])
                            st.dataframe(df, use_container_width=True, hide_index=True)

                            st.bar_chart(df.set_index("MeSH Term")["Papers"].head(20))
                        else:
                            st.info("No MeSH data found")
                    except Exception as e:
                        st.error(f"Error: {e}")

