# Common helper functions shared by both frontends
import os
import subprocess
import datetime as dt
import streamlit as st
from pathlib import Path

from . import APP_ROOT, settings

# Environment setup
BASE_ENV = os.environ.copy()
existing_py_path = BASE_ENV.get("PYTHONPATH")
base_py_path = str(APP_ROOT)
if existing_py_path:
    BASE_ENV["PYTHONPATH"] = f"{base_py_path}:{existing_py_path}"
else:
    BASE_ENV["PYTHONPATH"] = base_py_path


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
    """Display status message with colored border."""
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
    """Format research results into markdown for saving/copying."""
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

    if temperature is not None:
        lines.append(f"| Temperature | {temperature} |")
    if max_ctx is not None:
        lines.append(f"| Max context (chars) | {max_ctx:,} |")

    lines.append(f"| Collection(s) | {collection} |")

    if search_config:
        if search_config.get('min_similarity', 0) > 0:
            lines.append(f"| Min Similarity | {search_config['min_similarity']} |")
        if search_config.get('cross_bonus', 0) > 0:
            lines.append(f"| Cross-collection bonus | {search_config['cross_bonus']} |")

    lines.extend([
        "",
        "---",
        "",
        "## Response",
        answer,
        "",
        "---",
        "",
        "## Sources",
    ])

    for src in sources:
        lines.append(f"- **{src.get('pmid', 'N/A')}**: {src.get('title', 'Unknown')}")

    return "\n".join(lines)
