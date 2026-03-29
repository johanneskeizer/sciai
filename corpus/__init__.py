"""
Corpus management module for SciAI.

This module provides:
- CorpusManager: Create, build, refresh, and query corpora
- Quick corpus creation for simple keyword matches
- Clustering integration for corpus exploration
- MeSH analysis for corpus refinement
"""

from corpus.corpus_manager import CorpusManager, CorpusDefinition
from corpus.quick_corpus import create_quick_corpus

__all__ = ['CorpusManager', 'CorpusDefinition', 'create_quick_corpus']
