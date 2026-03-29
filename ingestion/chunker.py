from __future__ import annotations

import re
from typing import Dict, List

_AVG_TOKEN_CHARS = 4  # heuristic; keeps chunking compatible with token-based limits
_BOUNDARY_WINDOW = 300  # chars to search around nominal split point
_SENTENCE_END = re.compile(r'[.!?]\s')


def _find_sentence_boundary(text: str, nominal: int, window: int = _BOUNDARY_WINDOW) -> int:
    """Find the nearest sentence-ending boundary within ±window of nominal split point.

    Returns the index *after* the boundary whitespace (i.e. start of next sentence),
    or ``nominal`` unchanged if no boundary is found.
    """
    lo = max(0, nominal - window)
    hi = min(len(text), nominal + window)
    region = text[lo:hi]

    best_pos = None
    best_dist = window + 1

    for m in _SENTENCE_END.finditer(region):
        # Position in the original text (end of the match = start of next sentence)
        abs_pos = lo + m.end()
        dist = abs(abs_pos - nominal)
        if dist < best_dist:
            best_dist = dist
            best_pos = abs_pos

    return best_pos if best_pos is not None else nominal


def chunk(text: str, target_tokens: int = 1500, overlap_tokens: int = 200) -> List[str]:
    if not text:
        return []
    max_chars = max(target_tokens, 1) * _AVG_TOKEN_CHARS
    overlap_chars = max(min(overlap_tokens, target_tokens - 1), 0) * _AVG_TOKEN_CHARS
    chunks: List[str] = []
    start = 0
    length = len(text)
    while start < length:
        nominal_end = min(length, start + max_chars)
        if nominal_end < length:
            end = _find_sentence_boundary(text, nominal_end)
        else:
            end = nominal_end
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= length:
            break
        next_start = end - overlap_chars
        if next_start <= start:
            next_start = end
        start = next_start
    return chunks


def make_chunks(sections: List[Dict], target_tokens: int = 1500, overlap_tokens: int = 200) -> List[Dict]:
    """Split section dicts into chunk dicts."""
    out: List[Dict] = []
    for section in sections:
        text = section.get("text", "")
        if not text:
            continue
        pieces = chunk(text, target_tokens=target_tokens, overlap_tokens=overlap_tokens)
        if not pieces:
            continue
        base = {k: v for k, v in section.items() if k != "text"}
        for piece in pieces:
            entry = dict(base)
            entry["text"] = piece
            entry.setdefault("token_len", len(piece) // _AVG_TOKEN_CHARS)
            out.append(entry)
    return out
