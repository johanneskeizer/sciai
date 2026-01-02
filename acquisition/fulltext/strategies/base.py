#!/usr/bin/env python3
"""
Base class for fulltext discovery strategies.

A strategy is responsible for:
1. Determining if it can handle a paper (based on available metadata)
2. Discovering candidate URLs for that paper
3. Learning from successes to improve future performance

This follows the Strategy pattern and makes adding new sources trivial.
"""
import logging
from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any

from ..models import FulltextCandidate, StrategyMetrics


logger = logging.getLogger(__name__)


class DiscoveryStrategy(ABC):
    """
    Base class for all fulltext discovery strategies.
    
    Each strategy represents one way to find fulltext URLs
    (e.g., "query Unpaywall API", "construct PMC URL from PMID").
    """
    
    # Class-level configuration (override in subclasses)
    name: str = "base_strategy"
    priority: int = 5  # Higher = try first (0-10 scale)
    cost: str = "free"  # "free", "rate_limited", "paid"
    requires_api_key: bool = False
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the strategy.
        
        Args:
            config: Optional configuration dict (API keys, rate limits, etc.)
        """
        self.config = config or {}
        self.metrics = StrategyMetrics(strategy_name=self.name)
        self.logger = logging.getLogger(f"{__name__}.{self.name}")
    
    @abstractmethod
    def can_handle(self, paper: Dict[str, Any]) -> bool:
        """
        Check if this strategy can handle this paper.
        
        Args:
            paper: Dict with keys like pmid, doi, title, journal, etc.
        
        Returns:
            True if this strategy can find candidates for this paper
        
        Examples:
            - PMC strategy: returns True if paper has a PMID
            - DOI strategy: returns True if paper has a DOI
            - Publisher strategy: returns True if journal is recognized
        """
        pass
    
    @abstractmethod
    def discover(self, paper: Dict[str, Any]) -> List[FulltextCandidate]:
        """
        Discover candidate URLs for this paper.
        
        Args:
            paper: Dict with paper metadata
        
        Returns:
            List of FulltextCandidate objects, ordered by confidence
        
        Notes:
            - Should return empty list if no candidates found
            - Should catch and log exceptions internally
            - Should set appropriate confidence scores
        """
        pass
    
    def learn_from_success(self, paper: Dict[str, Any], url: str):
        """
        Update strategy metrics after a successful download.
        
        This allows strategies to learn which patterns work best
        (e.g., PMC works well for Nature journals).
        
        Args:
            paper: The paper that was successfully downloaded
            url: The URL that worked
        """
        journal = paper.get("journal")
        self.metrics.record_success(journal=journal)
        self.logger.debug(
            f"Success: {self.name} worked for {journal} (success rate: {self.metrics.success_rate:.2%})"
        )
    
    def learn_from_failure(self, paper: Dict[str, Any], error_type: str):
        """
        Update strategy metrics after a failure.
        
        Args:
            paper: The paper that failed
            error_type: Type of failure ("paywall", "error", "timeout")
        """
        journal = paper.get("journal")
        self.metrics.record_attempt(journal=journal)
        
        if error_type == "paywall":
            self.metrics.record_paywall()
        else:
            self.metrics.record_error()
    
    def get_adaptive_priority(self, paper: Dict[str, Any]) -> int:
        """
        Get adaptive priority for this paper based on learned patterns.
        
        Default implementation adjusts priority based on journal success rate.
        Subclasses can override for more sophisticated logic.
        
        Returns:
            Adjusted priority (can be higher or lower than base priority)
        """
        base_priority = self.priority
        
        journal = paper.get("journal")
        if not journal:
            return base_priority
        
        # Adjust based on journal-specific success rate
        journal_rate = self.metrics.journal_success_rate(journal)
        
        if journal_rate > 0.8:
            # Very high success for this journal
            return base_priority + 2
        elif journal_rate > 0.5:
            # Good success rate
            return base_priority + 1
        elif journal_rate < 0.2 and self.metrics.journal_attempts.get(journal, 0) > 5:
            # Consistently poor performance for this journal
            return base_priority - 2
        
        return base_priority
    
    def get_max_candidates(self) -> int:
        """
        Maximum number of candidates this strategy should return.
        
        Can be overridden by strategies that generate many candidates.
        """
        return 3
    
    def __repr__(self) -> str:
        return f"<{self.name} priority={self.priority} success_rate={self.metrics.success_rate:.2%}>"


class StructuredAPIStrategy(DiscoveryStrategy):
    """
    Base class for strategies that query structured APIs.
    
    Provides common functionality for rate limiting, caching, error handling.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.rate_limit_delay = self.config.get("rate_limit_delay", 0.1)
        self._last_request_time = 0.0
    
    def _rate_limit(self):
        """Simple rate limiting"""
        import time
        now = time.time()
        elapsed = now - self._last_request_time
        if elapsed < self.rate_limit_delay:
            time.sleep(self.rate_limit_delay - elapsed)
        self._last_request_time = time.time()
    
    def _make_request(self, url: str, timeout: int = 10) -> Optional[Dict]:
        """
        Make an API request with error handling.
        
        Returns:
            Parsed JSON response, or None on error
        """
        import requests
        
        self._rate_limit()
        
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as e:
            self.logger.warning(f"API request failed: {url} - {e}")
            return None


class PatternBasedStrategy(DiscoveryStrategy):
    """
    Base class for strategies that construct URLs from patterns.
    
    These don't require API calls, just construct URLs from metadata.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.patterns = self._get_patterns()
    
    @abstractmethod
    def _get_patterns(self) -> Dict[str, str]:
        """
        Return URL patterns for this strategy.
        
        Returns:
            Dict mapping pattern names to URL templates
        """
        pass
    
    def _construct_url(self, pattern: str, **kwargs) -> Optional[str]:
        """
        Safely construct a URL from a pattern.
        
        Returns:
            Constructed URL, or None if required fields missing
        """
        try:
            return pattern.format(**kwargs)
        except KeyError as e:
            self.logger.debug(f"Missing field for pattern: {e}")
            return None
