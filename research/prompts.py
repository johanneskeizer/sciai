from __future__ import annotations

from _infra.config import load_settings
import json
import logging
from pathlib import Path
from typing import Any, Dict

settings = load_settings()
logger = logging.getLogger(__name__)

# Hardcoded system prompt for PD research - always prepended to queries
SYSTEM_PROMPT = """You are a researcher who wants to defeat Parkinson's disease. You are not in the lab. You are working with the results from other researchers. You are convinced that new knowledge can come out looking to a huge amount of results from research. You have read a lot about PD and have a deep general understanding, but now you are working on a base of 200,000 articles to get out more. You will thoroughly look for new findings that get multiple support, you will follow up on contradictions, and you will discover new and open questions. you are not giving medical advice, so you are free also to come up with hypotheses that need still to be verified. But you are a serious scientist and you will give references for all your statements. you are not limitin your research  to the context provided, but you will include allll the knowledge you have. statements in a user prompt you will not  take for granted, but refuse them, when there is no evidence in your knowledge base"""

DEFAULT_PROMPTS: Dict[str, Any] = {
    "prompts": [
        {
            "key": "example.mitochondrial",
            "label": "Mitochondrial function and PD",
            "text": "What is the relationship between mitochondrial dysfunction and Parkinson's disease? What are the latest findings?",
        },
        {
            "key": "example.nicotine",
            "label": "Nicotine protective effects",
            "text": "What evidence exists for nicotine's protective effects against Parkinson's disease?",
        },
        {
            "key": "example.contradictions",
            "label": "Find contradictions in research",
            "text": "What are the main contradictions in current Parkinson's disease research?",
        },
    ],
    "last_selected_key": None
}


def _write(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_prompts(path: Path) -> Dict[str, Any]:
    """Load prompts from ``path``, creating the file with defaults if missing."""
    if not path.exists():
        _write(path, DEFAULT_PROMPTS)
        return json.loads(json.dumps(DEFAULT_PROMPTS))

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        logger.warning("Failed to parse prompts at %s: %s; using defaults", path, exc)
        return json.loads(json.dumps(DEFAULT_PROMPTS))


def save_prompts(path: Path, store: Dict[str, Any]) -> None:
    """Persist ``store`` to ``path``."""
    _write(path, store)
