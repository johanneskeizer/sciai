#!/usr/bin/env python3
"""
Fulltext Acquisition Coordinator.

This is the main orchestrator that:
1. Takes a batch of papers needing fulltext
2. Runs discovery strategies in priority order
3. Downloads candidates until success
4. Classifies the downloaded content
5. Updates database with results

This replaces the separate agent + step6 + step7 workflow.
"""
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

from .models import (
    FulltextCandidate,
    DownloadResult,
    ClassificationResult,
    PaperAcquisitionResult,
    CandidateState,
    ContentKind,
)
from .landing_extractor import LandingPageExtractor
from .strategies.base import DiscoveryStrategy


logger = logging.getLogger(__name__)


class FulltextCoordinator:
    """
    Main coordinator for fulltext acquisition.
    
    This orchestrates the entire pipeline:
    discovery -> download -> classification -> ingestion
    """
    
    def __init__(
        self,
        strategies: List[DiscoveryStrategy],
        downloader,  # Will be FulltextDownloader instance
        classifier,  # Will be ContentClassifier instance
        landing_extractor: Optional[LandingPageExtractor] = None,
        max_candidates_per_paper: int = 10,
        max_strategies_per_paper: int = 5,
    ):
        """
        Initialize coordinator.

        Args:
            strategies: List of discovery strategies (will be sorted by priority)
            downloader: Downloader instance
            classifier: Classifier instance
            landing_extractor: Optional extractor for PDF URLs from landing pages
            max_candidates_per_paper: Stop after trying this many URLs
            max_strategies_per_paper: Stop after trying this many strategies
        """
        self.strategies = sorted(strategies, key=lambda s: s.priority, reverse=True)
        self.downloader = downloader
        self.classifier = classifier
        self.landing_extractor = landing_extractor or LandingPageExtractor()
        self.max_candidates_per_paper = max_candidates_per_paper
        self.max_strategies_per_paper = max_strategies_per_paper

        self.logger = logging.getLogger(__name__)

        # Statistics
        self.stats = {
            "papers_processed": 0,
            "papers_succeeded": 0,
            "papers_failed": 0,
            "candidates_tried": 0,
            "candidates_succeeded": 0,
            "landing_extractions": 0,
            "landing_extraction_successes": 0,
        }
    
    def process_paper(self, paper: Dict[str, Any]) -> PaperAcquisitionResult:
        """
        Process a single paper through the full pipeline.
        
        Args:
            paper: Dict with keys: paper_id, pmid, doi, title, journal, etc.
        
        Returns:
            PaperAcquisitionResult with success/failure and details
        """
        paper_id = paper["paper_id"]
        self.logger.info(f"Processing paper {paper_id}")
        
        self.stats["papers_processed"] += 1
        
        candidates_tried = 0
        strategies_used = set()
        
        # Phase 1: Discovery - collect candidates from all applicable strategies
        all_candidates = []
        
        for strategy in self.strategies:
            if len(strategies_used) >= self.max_strategies_per_paper:
                self.logger.debug(f"Reached max strategies limit for paper {paper_id}")
                break
            
            if not strategy.can_handle(paper):
                continue
            
            strategies_used.add(strategy.name)
            
            try:
                # Get candidates from this strategy
                candidates = strategy.discover(paper)
                
                if candidates:
                    self.logger.debug(
                        f"Strategy {strategy.name} found {len(candidates)} candidates for paper {paper_id}"
                    )
                    all_candidates.extend(candidates)
                
            except Exception as e:
                self.logger.warning(
                    f"Strategy {strategy.name} failed for paper {paper_id}: {e}"
                )
                continue
        
        if not all_candidates:
            self.stats["papers_failed"] += 1
            return PaperAcquisitionResult(
                paper_id=paper_id,
                success=False,
                failure_reason="no_candidates_found",
                strategies_used=len(strategies_used),
            )
        
        # Sort candidates by priority and confidence
        all_candidates.sort(
            key=lambda c: (c.priority, c.confidence),
            reverse=True
        )
        
        self.logger.info(
            f"Paper {paper_id}: Found {len(all_candidates)} candidates from {len(strategies_used)} strategies"
        )
        
        # Phase 2: Download - try candidates in order until success
        for candidate in all_candidates[:self.max_candidates_per_paper]:
            if candidates_tried >= self.max_candidates_per_paper:
                self.logger.debug(f"Reached max candidates limit for paper {paper_id}")
                break
            
            candidates_tried += 1
            self.stats["candidates_tried"] += 1
            
            self.logger.debug(
                f"Trying candidate {candidates_tried}/{len(all_candidates)}: "
                f"{candidate.source} (priority={candidate.priority}, confidence={candidate.confidence:.2f})"
            )
            
            # Attempt download
            download_result = self.downloader.download(candidate)
            
            if download_result.success:
                # Phase 3: Classification
                classification = self.classifier.classify(
                    download_result.path,
                    download_result.content_type
                )

                # Only accept actual fulltext, not landing pages or paywalls
                if classification.kind in (ContentKind.FULLTEXT_PDF, ContentKind.FULLTEXT_HTML):
                    # Learn from success
                    strategy = self._get_strategy_by_source(candidate.source)
                    if strategy:
                        strategy.learn_from_success(paper, candidate.url)

                    # Real success!
                    self.stats["papers_succeeded"] += 1
                    self.stats["candidates_succeeded"] += 1

                    return PaperAcquisitionResult(
                        paper_id=paper_id,
                        success=True,
                        kind=classification.kind,
                        path=download_result.path,
                        source=candidate.source,
                        url=candidate.url,
                        sha256=download_result.sha256,
                        content_type=download_result.content_type,
                        bytes=download_result.bytes,
                        candidates_tried=candidates_tried,
                        strategies_used=len(strategies_used),
                    )
                elif classification.kind == ContentKind.LANDING:
                    # Try to extract fulltext URL from the landing page
                    self.logger.info(
                        f"Paper {paper_id}: Downloaded from {candidate.source} "
                        f"classified as landing — attempting PDF extraction"
                    )
                    extracted_result = self._try_landing_extraction(
                        paper, download_result, candidate, candidates_tried
                    )
                    if extracted_result and extracted_result.success:
                        self.stats["papers_succeeded"] += 1
                        self.stats["candidates_succeeded"] += 1
                        return extracted_result

                    # Extraction failed, continue to next candidate
                    strategy = self._get_strategy_by_source(candidate.source)
                    if strategy:
                        strategy.learn_from_failure(paper, "landing_page")
                    continue
                else:
                    # Downloaded something but it's not fulltext (paywall, scan, etc.)
                    self.logger.info(
                        f"Paper {paper_id}: Downloaded from {candidate.source} "
                        f"but classified as {classification.kind.value} — trying next candidate"
                    )
                    strategy = self._get_strategy_by_source(candidate.source)
                    if strategy:
                        strategy.learn_from_failure(paper, "landing_page")
                    continue
            
            # Download failed
            else:
                # Learn from failure
                strategy = self._get_strategy_by_source(candidate.source)
                if strategy:
                    error_type = "paywall" if download_result.status == "paywall" else "error"
                    strategy.learn_from_failure(paper, error_type)
                
                # Log the failure
                self.logger.debug(
                    f"Candidate failed: {candidate.source} - {download_result.status}"
                )
                
                # If it's a permanent failure (paywall), continue to next candidate
                # If it's temporary, we could retry later
                continue
        
        # All candidates failed
        self.stats["papers_failed"] += 1
        return PaperAcquisitionResult(
            paper_id=paper_id,
            success=False,
            failure_reason="all_candidates_failed",
            candidates_tried=candidates_tried,
            strategies_used=len(strategies_used),
        )
    
    def process_batch(
        self, 
        papers: List[Dict[str, Any]]
    ) -> List[PaperAcquisitionResult]:
        """
        Process a batch of papers.
        
        Args:
            papers: List of paper dicts
        
        Returns:
            List of results
        """
        results = []
        
        for i, paper in enumerate(papers, 1):
            self.logger.info(f"Processing paper {i}/{len(papers)}: {paper['paper_id']}")
            
            try:
                result = self.process_paper(paper)
                results.append(result)
            except Exception as e:
                self.logger.error(f"Failed to process paper {paper['paper_id']}: {e}")
                results.append(PaperAcquisitionResult(
                    paper_id=paper["paper_id"],
                    success=False,
                    failure_reason=f"exception: {str(e)}",
                ))
        
        return results
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about processing"""
        stats = self.stats.copy()
        
        if stats["papers_processed"] > 0:
            stats["success_rate"] = stats["papers_succeeded"] / stats["papers_processed"]
        else:
            stats["success_rate"] = 0.0
        
        if stats["candidates_tried"] > 0:
            stats["candidate_success_rate"] = stats["candidates_succeeded"] / stats["candidates_tried"]
        else:
            stats["candidate_success_rate"] = 0.0
        
        # Add strategy-level stats
        stats["strategy_stats"] = {
            strategy.name: {
                "success_rate": strategy.metrics.success_rate,
                "total_attempts": strategy.metrics.total_attempts,
                "successes": strategy.metrics.successes,
            }
            for strategy in self.strategies
        }
        
        return stats
    
    def _try_landing_extraction(
        self,
        paper: Dict[str, Any],
        download_result: DownloadResult,
        original_candidate: FulltextCandidate,
        candidates_tried: int,
    ) -> Optional[PaperAcquisitionResult]:
        """
        Try to extract a fulltext URL from a downloaded landing page,
        then download and classify the extracted URL.

        Returns:
            PaperAcquisitionResult if extraction + download succeeded, else None
        """
        self.stats["landing_extractions"] += 1

        html_content = LandingPageExtractor.read_html_file(download_result.path)
        if not html_content:
            return None

        extracted = self.landing_extractor.extract(
            html_content, original_candidate.url, paper["paper_id"]
        )
        if not extracted:
            self.logger.debug(
                f"Paper {paper['paper_id']}: No URLs extracted from landing page"
            )
            return None

        # Try each extracted candidate (limit to 3)
        for ext_candidate in extracted[:3]:
            self.logger.info(
                f"Paper {paper['paper_id']}: Trying extracted URL from landing: "
                f"{ext_candidate.source} -> {ext_candidate.url}"
            )
            ext_download = self.downloader.download(ext_candidate)
            if not ext_download.success:
                continue

            ext_class = self.classifier.classify(
                ext_download.path, ext_download.content_type
            )
            if ext_class.kind in (ContentKind.FULLTEXT_PDF, ContentKind.FULLTEXT_HTML):
                self.stats["landing_extraction_successes"] += 1
                return PaperAcquisitionResult(
                    paper_id=paper["paper_id"],
                    success=True,
                    kind=ext_class.kind,
                    path=ext_download.path,
                    source=ext_candidate.source,
                    url=ext_candidate.url,
                    sha256=ext_download.sha256,
                    content_type=ext_download.content_type,
                    bytes=ext_download.bytes,
                    candidates_tried=candidates_tried,
                    strategies_used=0,
                )

        return None

    def _get_strategy_by_source(self, source: str) -> Optional[DiscoveryStrategy]:
        """Get strategy by source name (for learning)"""
        # Source names like "pmc_pdf", "unpaywall", etc.
        # Extract base name
        base_name = source.split("_")[0]
        
        for strategy in self.strategies:
            if strategy.name == base_name:
                return strategy
        
        return None
    
    def print_statistics(self):
        """Print processing statistics"""
        stats = self.get_statistics()
        
        print("\n" + "=" * 60)
        print("FULLTEXT ACQUISITION STATISTICS")
        print("=" * 60)
        print(f"Papers processed: {stats['papers_processed']}")
        print(f"Papers succeeded: {stats['papers_succeeded']} ({stats['success_rate']:.1%})")
        print(f"Papers failed:    {stats['papers_failed']}")
        print(f"\nCandidates tried:     {stats['candidates_tried']}")
        print(f"Candidates succeeded: {stats['candidates_succeeded']} ({stats['candidate_success_rate']:.1%})")
        
        print("\nStrategy Performance:")
        print("-" * 60)
        for strategy_name, strategy_stats in stats["strategy_stats"].items():
            if strategy_stats["total_attempts"] > 0:
                print(
                    f"  {strategy_name:15s}: "
                    f"{strategy_stats['successes']:3d}/{strategy_stats['total_attempts']:3d} "
                    f"({strategy_stats['success_rate']:.1%})"
                )
        print("=" * 60 + "\n")


class FulltextCoordinatorBuilder:
    """
    Builder for creating a configured FulltextCoordinator.
    
    This simplifies the setup process.
    """
    
    def __init__(self):
        self.strategies = []
        self.downloader = None
        self.classifier = None
        self.config = {}
    
    def with_structured_strategies(self, config: Dict[str, Any]):
        """Add structured API strategies (PMC, Unpaywall, etc.)"""
        from .strategies.structured import create_structured_strategies
        self.strategies.extend(create_structured_strategies(config))
        return self
    
    def with_preprint_and_publisher_strategies(self):
        """Add preprint and publisher strategies"""
        from .strategies.preprints_publishers import create_preprint_and_publisher_strategies
        self.strategies.extend(create_preprint_and_publisher_strategies())
        return self
    
    def with_downloader(self, downloader):
        """Set the downloader"""
        self.downloader = downloader
        return self
    
    def with_classifier(self, classifier):
        """Set the classifier"""
        self.classifier = classifier
        return self
    
    def with_config(self, **kwargs):
        """Set configuration options"""
        self.config.update(kwargs)
        return self
    
    def build(self) -> FulltextCoordinator:
        """Build the coordinator"""
        if not self.downloader:
            raise ValueError("Downloader not set")
        if not self.classifier:
            raise ValueError("Classifier not set")
        if not self.strategies:
            raise ValueError("No strategies configured")
        
        return FulltextCoordinator(
            strategies=self.strategies,
            downloader=self.downloader,
            classifier=self.classifier,
            max_candidates_per_paper=self.config.get("max_candidates_per_paper", 10),
            max_strategies_per_paper=self.config.get("max_strategies_per_paper", 5),
        )
