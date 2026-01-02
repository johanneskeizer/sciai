from __future__ import annotations

from typing import Dict, List

_AVG_TOKEN_CHARS = 4  # heuristic; keeps chunking compatible with token-based limits


def chunk(text: str, target_tokens: int = 1500, overlap_tokens: int = 200) -> List[str]:
    if not text:
        return []
    max_chars = max(target_tokens, 1) * _AVG_TOKEN_CHARS
    overlap_chars = max(min(overlap_tokens, target_tokens - 1), 0) * _AVG_TOKEN_CHARS
    chunks: List[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(length, start + max_chars)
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
