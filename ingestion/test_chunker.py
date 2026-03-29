#!/usr/bin/env python3
"""Unit tests for sentence-boundary-aware chunker."""

from chunker import chunk, _AVG_TOKEN_CHARS

TARGET = 1500  # tokens
OVERLAP = 200  # tokens
MAX_CHARS = TARGET * _AVG_TOKEN_CHARS  # 6000
WINDOW = 300


def _make_sentences(n_sentences: int, sentence_len: int = 120) -> str:
    """Build synthetic text of n_sentences, each ~sentence_len chars."""
    sentences = []
    for i in range(n_sentences):
        body = f"Sentence number {i:04d} " + ("word " * ((sentence_len - 25) // 5))
        sentences.append(body.rstrip() + ".")
    return " ".join(sentences)


def test_splits_at_sentence_boundary():
    """Chunks should end at sentence boundaries, not mid-word."""
    text = _make_sentences(130)  # ~15,600 chars
    chunks = chunk(text, target_tokens=TARGET, overlap_tokens=OVERLAP)

    assert len(chunks) >= 2, f"Expected multiple chunks, got {len(chunks)}"

    # All chunks except the last should end with a sentence-ending char
    for i, c in enumerate(chunks[:-1]):
        stripped = c.rstrip()
        assert stripped[-1] in '.!?', (
            f"Chunk {i} does not end at sentence boundary: "
            f"...'{stripped[-30:]}'"
        )
    print(f"  PASS: {len(chunks)} chunks, all non-final chunks end at sentence boundary")


def test_chunk_lengths_reasonable():
    """Chunk lengths should stay near target, not balloon."""
    text = _make_sentences(130)
    chunks = chunk(text, target_tokens=TARGET, overlap_tokens=OVERLAP)

    max_allowed = MAX_CHARS + WINDOW + 200  # tolerance for boundary search
    for i, c in enumerate(chunks):
        assert len(c) <= max_allowed, (
            f"Chunk {i} too long: {len(c)} chars (max allowed {max_allowed})"
        )
        # Non-final chunks should be at least 70% of target
        if i < len(chunks) - 1:
            assert len(c) >= MAX_CHARS * 0.7, (
                f"Chunk {i} too short: {len(c)} chars (min ~{int(MAX_CHARS * 0.7)})"
            )
    print(f"  PASS: all chunk lengths within expected range "
          f"({min(len(c) for c in chunks)}-{max(len(c) for c in chunks)} chars)")


def test_no_boundary_fallback():
    """Text with no sentence boundaries should split without error."""
    # A continuous string with no periods, question marks, or exclamation marks
    text = "abcdefgh " * 2000  # 18,000 chars, no sentence endings
    chunks = chunk(text, target_tokens=TARGET, overlap_tokens=OVERLAP)

    assert len(chunks) >= 2, f"Expected multiple chunks, got {len(chunks)}"
    for i, c in enumerate(chunks):
        assert len(c) > 0, f"Chunk {i} is empty"
    print(f"  PASS: no-boundary text produced {len(chunks)} chunks without error")


def test_short_text_single_chunk():
    """Text shorter than target should produce exactly 1 chunk."""
    text = "This is a short text. Only one chunk expected."
    chunks = chunk(text, target_tokens=TARGET, overlap_tokens=OVERLAP)
    assert len(chunks) == 1, f"Expected 1 chunk, got {len(chunks)}"
    assert chunks[0] == text.strip()
    print(f"  PASS: short text -> 1 chunk")


def test_empty_text():
    """Empty text should produce no chunks."""
    assert chunk("") == []
    assert chunk(None) == []
    print(f"  PASS: empty/None text -> 0 chunks")


if __name__ == "__main__":
    print("Running chunker tests...\n")
    test_splits_at_sentence_boundary()
    test_chunk_lengths_reasonable()
    test_no_boundary_fallback()
    test_short_text_single_chunk()
    test_empty_text()
    print("\nAll tests passed.")
