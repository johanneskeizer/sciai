# === modules/storage.py (Weaviate version; no Pinecone) ===
"""
Shared controls for saving CPA drafts locally and to Weaviate.
"""
import os
import uuid
from datetime import datetime
from typing import List

import requests
import streamlit as st
from fpdf import FPDF

from process.common_weaviate import get_weaviate_cfg, preflight_schema, rfc3339_now


# Lazy loaded embedding model (SentenceTransformer)
_MODEL = None


def _embed(text: str) -> List[float]:
    """Return a normalized MPNet embedding for the supplied text."""
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer

        model_dir = os.getenv("MPNET_MODEL_DIR")
        if model_dir and os.path.exists(model_dir):
            _MODEL = SentenceTransformer(model_dir)
        else:
            _MODEL = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
    return _MODEL.encode([text], normalize_embeddings=True)[0].tolist()


def _auto_title(text: str, fallback: str = "note") -> str:
    first_line = (text or "").strip().splitlines()[0] if text else ""
    return first_line[:120] if first_line else fallback


def save_controls(draft, revised, config):
    """Render the CPA save/export controls."""
    del config  # legacy hook; keep signature for callers

    text = (revised or draft or "").strip()
    if not text:
        st.warning("Nothing to save.")
        return

    st.markdown("### 📦 Save Options")

    # --- A) Upload to Weaviate ---
    with st.expander("⬆️ Save to Weaviate", expanded=False):
        # Updated taxonomy matching prompts.json and file_upload_form.py
        sections = st.multiselect(
            "Section(s)",
            ["Io", "health", "finance", "travel", "ICTKM", "wine+food", "worldviews"],
            default=["Io"],
            key="cpa_sections",
        )
        user_title = st.text_input("Title (optional)", value="", key="cpa_title")
        doc_title = user_title.strip() or _auto_title(text)
        doc_date = st.text_input("Date (RFC3339)", value=rfc3339_now(), key="cpa_date")

        if st.button("📌 Upload object", use_container_width=True, key="weaviate_upsert"):
            try:
                weaviate_url, class_name, headers = get_weaviate_cfg()
                preflight_schema()  # ensure the schema/class exists

                vector = _embed(text)
                properties = {
                    "section": sections or ["Io"],
                    "title": doc_title,
                    "date": doc_date,
                    "text": text,
                    "source": "CPA",
                }
                obj_id = uuid.uuid4().hex
                payload = {
                    "class": class_name,
                    "properties": properties,
                    "id": obj_id,
                    "vector": vector,
                }
                resp = requests.post(
                    f"{weaviate_url}/v1/objects",
                    json=payload,
                    headers=headers,
                    timeout=60,
                )
                resp.raise_for_status()
                st.success(f"✅ Uploaded to Weaviate as {obj_id} ({class_name})")
            except Exception as exc:
                st.error(f"❌ Weaviate upload failed: {exc}")

    # --- B) Local downloads (HTML/TXT/PDF) ---
    st.markdown("### 💾 Download")
    file_format = st.selectbox(
        "Choose file format",
        ["HTML", "TXT", "PDF"],
        key="download_format",
    )
    now = datetime.now().strftime("%Y-%m-%d_%H%M")
    filename = f"CPA_{now}.{file_format.lower()}"

    if file_format == "HTML":
        content = f"<html><body><pre>{text}</pre></body></html>"
        mime = "text/html"
        data = content.encode("utf-8")
    elif file_format == "TXT":
        mime = "text/plain"
        data = text.encode("utf-8")
    else:  # PDF
        pdf = FPDF()
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.set_font("Arial", "", 12)
        for line in text.split("\n"):
            pdf.multi_cell(0, 10, line)
        data = pdf.output(dest="S").encode("latin1")
        mime = "application/pdf"

    st.download_button(
        label=f"⬇️ Download as {file_format}",
        file_name=filename,
        mime=mime,
        data=data,
        use_container_width=True,
    )
