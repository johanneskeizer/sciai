#!/usr/bin/env python3
"""
Discovery strategies for fulltext acquisition.

Available strategies:
- Structured APIs: PMC, Unpaywall, Crossref, OpenAlex, CORE
- Preprints: arXiv, bioRxiv, medRxiv
- Publishers: Elsevier, Springer, Wiley, Nature, etc.

To add a custom strategy, subclass DiscoveryStrategy or one of:
- StructuredAPIStrategy (for API-based sources)
- PatternBasedStrategy (for URL construction)
"""

from .base import (
    DiscoveryStrategy,
    StructuredAPIStrategy,
    PatternBasedStrategy,
)

from .structured import (
    PMCStrategy,
    UnpaywallStrategy,
    CrossrefStrategy,
    OpenAlexStrategy,
    COREStrategy,
    create_structured_strategies,
)

from .preprints_publishers import (
    PreprintStrategy,
    PublisherStrategy,
    create_preprint_and_publisher_strategies,
)


__all__ = [
    # Base classes
    "DiscoveryStrategy",
    "StructuredAPIStrategy",
    "PatternBasedStrategy",
    
    # Structured strategies
    "PMCStrategy",
    "UnpaywallStrategy",
    "CrossrefStrategy",
    "OpenAlexStrategy",
    "COREStrategy",
    "create_structured_strategies",
    
    # Preprint and publisher strategies
    "PreprintStrategy",
    "PublisherStrategy",
    "create_preprint_and_publisher_strategies",
]
