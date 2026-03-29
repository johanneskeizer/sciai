#!/usr/bin/env python3
"""
Fulltext Acquisition System

A modular, extensible system for discovering and downloading full-text
scientific papers from multiple sources.

Key Features:
- Strategy pattern for easy addition of new sources
- Adaptive learning from success/failure
- Content-addressed storage
- Robust error handling
- Comprehensive classification

Usage:
    from acquisition.fulltext import FulltextCoordinatorBuilder
    
    coordinator = (
        FulltextCoordinatorBuilder()
        .with_structured_strategies(config={
            "unpaywall_email": "your@email.com",
            "openalex_email": "your@email.com",
        })
        .with_preprint_and_publisher_strategies()
        .with_downloader(downloader)
        .with_classifier(classifier)
        .build()
    )
    
    results = coordinator.process_batch(papers)
"""

__version__ = "0.1.0"

# Core components
from .coordinator import FulltextCoordinator, FulltextCoordinatorBuilder
from .downloader import FulltextDownloader
from .classifier import ContentClassifier
from .landing_extractor import LandingPageExtractor

# Data models
from .models import (
    FulltextCandidate,
    DownloadResult,
    ClassificationResult,
    PaperAcquisitionResult,
    ContentKind,
    CandidateState,
)

# Strategy base classes (for custom strategies)
from .strategies.base import (
    DiscoveryStrategy,
    StructuredAPIStrategy,
    PatternBasedStrategy,
)

# Strategy factories
from .strategies.structured import create_structured_strategies
from .strategies.preprints_publishers import create_preprint_and_publisher_strategies


__all__ = [
    # Core
    "FulltextCoordinator",
    "FulltextCoordinatorBuilder",
    "FulltextDownloader",
    "ContentClassifier",
    "LandingPageExtractor",
    
    # Models
    "FulltextCandidate",
    "DownloadResult",
    "ClassificationResult",
    "PaperAcquisitionResult",
    "ContentKind",
    "CandidateState",
    
    # Strategy bases
    "DiscoveryStrategy",
    "StructuredAPIStrategy",
    "PatternBasedStrategy",
    
    # Strategy factories
    "create_structured_strategies",
    "create_preprint_and_publisher_strategies",
]
