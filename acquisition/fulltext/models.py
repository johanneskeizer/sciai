#!/usr/bin/env python3
"""
Data models for fulltext acquisition pipeline.
These are simple, focused data structures that avoid over-engineering.
"""
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional, Dict, Any


class CandidateState(str, Enum):
    """States a fulltext candidate can be in"""
    QUEUED = "queued"
    DOWNLOADING = "downloading"
    DOWNLOADED = "downloaded"
    CLASSIFIED = "classified"
    PAYWALL = "paywall"
    ERROR = "error"


class ContentKind(str, Enum):
    """Classification of downloaded content"""
    FULLTEXT_HTML = "fulltext_html"
    FULLTEXT_PDF = "fulltext_pdf"
    SCAN_PDF = "scan_pdf"
    LANDING = "landing"
    PAYWALL = "paywall"


@dataclass
class FulltextCandidate:
    """
    A candidate URL for downloading fulltext.
    
    This represents a single URL that might contain the fulltext
    of a paper, discovered by one of the strategies.
    """
    paper_id: int
    url: str
    source: str  # e.g., "pmc", "unpaywall", "crossref", "openalex"
    priority: int  # Higher = try first
    confidence: float = 1.0  # 0-1, how confident we are this will work
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # State tracking (populated during processing)
    state: CandidateState = CandidateState.QUEUED
    attempts: int = 0
    last_error: Optional[str] = None
    
    def __post_init__(self):
        """Validate the candidate"""
        if not self.url.startswith(('http://', 'https://')):
            raise ValueError(f"Invalid URL: {self.url}")
        if not 0 <= self.confidence <= 1:
            raise ValueError(f"Confidence must be 0-1, got {self.confidence}")


@dataclass
class DownloadResult:
    """
    Result of attempting to download a candidate URL.
    """
    success: bool
    status: str  # "success", "paywall", "error", "timeout", "http_403", etc.
    
    # On success:
    content_type: Optional[str] = None
    bytes: Optional[int] = None
    sha256: Optional[str] = None
    path: Optional[Path] = None
    
    # On failure:
    error: Optional[str] = None
    http_code: Optional[int] = None
    
    def is_retryable(self) -> bool:
        """Should we retry this candidate later?"""
        # Paywalls and auth failures are permanent
        if self.status in ["paywall"] or self.http_code in [401, 402, 403, 451]:
            return False
        # Temporary failures can be retried
        if self.status in ["timeout", "connection_error"] or self.http_code in [429, 503]:
            return True
        # Other errors are ambiguous
        return False


@dataclass
class ClassificationResult:
    """
    Result of classifying downloaded content.
    """
    kind: ContentKind
    confidence: float  # 0-1
    details: Dict[str, Any] = field(default_factory=dict)
    
    # For HTML: text length, paywall indicators
    # For PDF: page count, text length, is_scanned


@dataclass
class PaperAcquisitionResult:
    """
    Overall result of attempting to acquire fulltext for one paper.
    """
    paper_id: int
    success: bool

    # If successful:
    kind: Optional[ContentKind] = None
    path: Optional[Path] = None
    source: Optional[str] = None  # Which strategy succeeded
    url: Optional[str] = None
    sha256: Optional[str] = None
    content_type: Optional[str] = None  # HTTP Content-Type
    bytes: Optional[int] = None  # File size

    # Metrics:
    candidates_tried: int = 0
    strategies_used: int = 0

    # If failed:
    failure_reason: Optional[str] = None

    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class StrategyMetrics:
    """
    Track success metrics for a strategy to enable learning.
    """
    strategy_name: str
    total_attempts: int = 0
    successes: int = 0
    paywalls: int = 0
    errors: int = 0
    
    # Per-journal success rates (for adaptive prioritization)
    journal_successes: Dict[str, int] = field(default_factory=dict)
    journal_attempts: Dict[str, int] = field(default_factory=dict)
    
    @property
    def success_rate(self) -> float:
        """Overall success rate"""
        if self.total_attempts == 0:
            return 0.0
        return self.successes / self.total_attempts
    
    def journal_success_rate(self, journal: str) -> float:
        """Success rate for a specific journal"""
        attempts = self.journal_attempts.get(journal, 0)
        if attempts == 0:
            return self.success_rate  # Fall back to overall rate
        successes = self.journal_successes.get(journal, 0)
        return successes / attempts
    
    def record_attempt(self, journal: Optional[str] = None):
        """Record an attempt"""
        self.total_attempts += 1
        if journal:
            self.journal_attempts[journal] = self.journal_attempts.get(journal, 0) + 1
    
    def record_success(self, journal: Optional[str] = None):
        """Record a successful download"""
        self.successes += 1
        if journal:
            self.journal_successes[journal] = self.journal_successes.get(journal, 0) + 1
    
    def record_paywall(self):
        """Record a paywall"""
        self.paywalls += 1
    
    def record_error(self):
        """Record an error"""
        self.errors += 1
