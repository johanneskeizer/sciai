#!/usr/bin/env python3
"""
Preprint and publisher-specific strategies.

These handle:
- arXiv, bioRxiv, medRxiv (preprint servers)
- Publisher-specific URL patterns (Elsevier, Springer, Wiley, Nature, etc.)
"""
import re
from typing import List, Dict, Any, Optional

from .base import PatternBasedStrategy
from ..models import FulltextCandidate


class PreprintStrategy(PatternBasedStrategy):
    """
    Strategy for preprint servers (arXiv, bioRxiv, medRxiv).
    
    Preprints are often freely available and can be identified
    by DOI patterns or title mentions.
    """
    name = "preprints"
    priority = 9  # High priority - preprints are free
    cost = "free"
    
    def _get_patterns(self) -> Dict[str, str]:
        return {
            "arxiv_pdf": "https://arxiv.org/pdf/{arxiv_id}.pdf",
            "arxiv_abs": "https://arxiv.org/abs/{arxiv_id}",
            "biorxiv_pdf": "https://www.biorxiv.org/content/{doi}.full.pdf",
            "medrxiv_pdf": "https://www.medrxiv.org/content/{doi}.full.pdf",
        }
    
    def can_handle(self, paper: Dict[str, Any]) -> bool:
        """Can handle if paper has indicators of being a preprint"""
        doi = (paper.get("doi") or "").lower()
        title = (paper.get("title") or "").lower()
        
        # Check for preprint DOI patterns
        if any(pattern in doi for pattern in ["10.1101", "arxiv"]):
            return True
        
        # Check for preprint mentions in title
        if any(word in title for word in ["arxiv", "biorxiv", "medrxiv", "preprint"]):
            return True
        
        return False
    
    def discover(self, paper: Dict[str, Any]) -> List[FulltextCandidate]:
        """Discover preprint URLs"""
        candidates = []
        doi = paper.get("doi", "")
        title = paper.get("title", "")
        
        # arXiv detection
        arxiv_id = self._extract_arxiv_id(doi, title)
        if arxiv_id:
            # PDF version
            pdf_url = self._construct_url(self.patterns["arxiv_pdf"], arxiv_id=arxiv_id)
            if pdf_url:
                candidates.append(FulltextCandidate(
                    paper_id=paper["paper_id"],
                    url=pdf_url,
                    source="arxiv_pdf",
                    priority=9,
                    confidence=0.90,
                    metadata={"arxiv_id": arxiv_id}
                ))
            
            # Abstract page (as fallback)
            abs_url = self._construct_url(self.patterns["arxiv_abs"], arxiv_id=arxiv_id)
            if abs_url:
                candidates.append(FulltextCandidate(
                    paper_id=paper["paper_id"],
                    url=abs_url,
                    source="arxiv_abs",
                    priority=7,
                    confidence=0.70,
                    metadata={"arxiv_id": arxiv_id}
                ))
        
        # bioRxiv detection (DOI pattern: 10.1101/*)
        if doi and "10.1101" in doi:
            pdf_url = self._construct_url(self.patterns["biorxiv_pdf"], doi=doi)
            if pdf_url:
                candidates.append(FulltextCandidate(
                    paper_id=paper["paper_id"],
                    url=pdf_url,
                    source="biorxiv_pdf",
                    priority=9,
                    confidence=0.85,
                ))
        
        # medRxiv detection (DOI pattern: 10.1101/* but from medrxiv domain)
        if doi and "10.1101" in doi:
            # Try medRxiv as well (same DOI prefix but different server)
            pdf_url = self._construct_url(self.patterns["medrxiv_pdf"], doi=doi)
            if pdf_url:
                candidates.append(FulltextCandidate(
                    paper_id=paper["paper_id"],
                    url=pdf_url,
                    source="medrxiv_pdf",
                    priority=9,
                    confidence=0.80,
                ))
        
        return candidates
    
    def _extract_arxiv_id(self, doi: str, title: str) -> Optional[str]:
        """
        Extract arXiv ID from DOI or title.
        
        arXiv IDs can look like:
        - Old style: math/0309136
        - New style: 1501.00001
        """
        # Check DOI first
        if doi and "arxiv" in doi.lower():
            # Extract ID from DOI like "10.48550/arxiv.1501.00001"
            match = re.search(r'arxiv\.(\d{4}\.\d{4,5})', doi, re.IGNORECASE)
            if match:
                return match.group(1)

        # Check title
        if title and "arxiv" in title.lower():
            # Look for pattern like "arxiv:1501.00001" or "arXiv 1501.00001"
            match = re.search(r'arxiv[:\s]+(\d{4}\.\d{4,5})', title, re.IGNORECASE)
            if match:
                return match.group(1)
        
        return None


class PublisherStrategy(PatternBasedStrategy):
    """
    Strategy for publisher-specific URL patterns.
    
    Different publishers have predictable URL structures.
    This strategy constructs URLs based on publisher and DOI.
    """
    name = "publishers"
    priority = 9  # Lower than structured APIs
    cost = "free"
    
    # Publisher URL patterns
    PUBLISHER_PATTERNS = {
        "elsevier": {
            "sciencedirect": "https://www.sciencedirect.com/science/article/pii/{pii}",
            "doi": "https://www.sciencedirect.com/science/article/{doi}",
        },
        "springer": {
            "doi": "https://link.springer.com/article/{doi}",
            "pdf": "https://link.springer.com/content/pdf/{doi}.pdf",
        },
        "wiley": {
            "doi": "https://onlinelibrary.wiley.com/doi/{doi}",
            "pdf": "https://onlinelibrary.wiley.com/doi/pdf/{doi}",
        },
        "nature": {
            "doi": "https://www.nature.com/articles/{article_id}",
            "pdf": "https://www.nature.com/articles/{article_id}.pdf",
        },
        "taylor_francis": {
            "doi": "https://www.tandfonline.com/doi/full/{doi}",
            "pdf": "https://www.tandfonline.com/doi/pdf/{doi}",
        },
        "sage": {
            "doi": "https://journals.sagepub.com/doi/{doi}",
            "pdf": "https://journals.sagepub.com/doi/pdf/{doi}",
        },
    }
    
    # Map journal names to publishers (partial list)
    JOURNAL_TO_PUBLISHER = {
        # Nature family
        "nature": "nature",
        "nature medicine": "nature",
        "nature neuroscience": "nature",
        "nature genetics": "nature",
        
        # Elsevier
        "cell": "elsevier",
        "neuron": "elsevier",
        "the lancet": "elsevier",
        "lancet neurology": "elsevier",
        
        # Springer
        "brain": "springer",
        
        # Wiley
        "movement disorders": "wiley",
        "annals of neurology": "wiley",
    }
    
    def _get_patterns(self) -> Dict[str, str]:
        # Flatten all publisher patterns
        patterns = {}
        for publisher, pub_patterns in self.PUBLISHER_PATTERNS.items():
            for name, pattern in pub_patterns.items():
                patterns[f"{publisher}_{name}"] = pattern
        return patterns
    
    def can_handle(self, paper: Dict[str, Any]) -> bool:
        """Can handle if we can identify the publisher"""
        journal = (paper.get("journal") or "").lower()
        doi = (paper.get("doi") or "").lower()
        
        # Check if we recognize the journal
        if any(j in journal for j in self.JOURNAL_TO_PUBLISHER.keys()):
            return True
        
        # Check DOI prefix patterns
        if doi:
            if any(pattern in doi for pattern in ["10.1016", "10.1007", "10.1002", "10.1038", "10.1080", "10.1177"]):
                return True
        
        return False
    
    def discover(self, paper: Dict[str, Any]) -> List[FulltextCandidate]:
        """Construct publisher URLs"""
        candidates = []

        publisher = self._identify_publisher(paper)
        if not publisher:
            return candidates

        doi = paper.get("doi")
        if not doi:
            return candidates

        patterns = self.PUBLISHER_PATTERNS.get(publisher, {})

        # Build template variables — most publishers use {doi},
        # but Nature uses {article_id} extracted from the DOI
        template_vars = {"doi": doi}
        if publisher == "nature":
            # Nature DOI: "10.1038/s41586-025-10059-1"
            # Article ID: "s41586-025-10059-1" (everything after the slash)
            parts = doi.split("/", 1)
            template_vars["article_id"] = parts[1] if len(parts) > 1 else doi

        # Try PDF pattern if available
        if "pdf" in patterns:
            pdf_url = self._construct_url(patterns["pdf"], **template_vars)
            if pdf_url:
                candidates.append(FulltextCandidate(
                    paper_id=paper["paper_id"],
                    url=pdf_url,
                    source=f"{publisher}_pdf",
                    priority=6,
                    confidence=0.60,
                    metadata={"publisher": publisher}
                ))

        # Try DOI landing page
        if "doi" in patterns:
            landing_url = self._construct_url(patterns["doi"], **template_vars)
            if landing_url:
                candidates.append(FulltextCandidate(
                    paper_id=paper["paper_id"],
                    url=landing_url,
                    source=f"{publisher}_landing",
                    priority=5,
                    confidence=0.50,
                    metadata={"publisher": publisher}
                ))

        return candidates
    
    def _identify_publisher(self, paper: Dict[str, Any]) -> Optional[str]:
        """Identify publisher from journal name or DOI"""
        journal = (paper.get("journal") or "").lower()
        doi = (paper.get("doi") or "").lower()
        
        # Check journal name
        for journal_pattern, publisher in self.JOURNAL_TO_PUBLISHER.items():
            if journal_pattern in journal:
                return publisher
        
        # Check DOI prefix
        if "10.1016" in doi:
            return "elsevier"
        elif "10.1007" in doi:
            return "springer"
        elif "10.1002" in doi:
            return "wiley"
        elif "10.1038" in doi:
            return "nature"
        elif "10.1080" in doi:
            return "taylor_francis"
        elif "10.1177" in doi:
            return "sage"
        
        return None


def create_preprint_and_publisher_strategies() -> List[PatternBasedStrategy]:
    """
    Create preprint and publisher strategies.
    
    These don't need configuration.
    
    Returns:
        List of strategy instances
    """
    return [
        PreprintStrategy(),
        PublisherStrategy(),
    ]
