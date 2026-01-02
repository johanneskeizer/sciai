#!/usr/bin/env python3
"""
Structured API strategies for fulltext discovery.

These strategies query well-documented APIs with reliable data:
- PMC (PubMed Central)
- Unpaywall
- Crossref
- OpenAlex
- CORE

Priority order (highest first):
1. PMC - most reliable, clean XML/PDF
2. OpenAlex - comprehensive, well-maintained
3. Crossref - official DOI metadata with links
4. Unpaywall - good OA coverage
5. CORE - repository aggregator
"""
import logging
from typing import List, Dict, Any, Optional

from .base import StructuredAPIStrategy, PatternBasedStrategy
from ..models import FulltextCandidate


logger = logging.getLogger(__name__)


class PMCStrategy(PatternBasedStrategy):
    """
    PubMed Central strategy - highest reliability for PMC papers.
    
    PMC is the gold standard for biomedical open access content.
    If a paper is in PMC, we should get it from there.
    """
    name = "pmc"
    priority = 10  # Highest priority
    cost = "free"
    
    def _get_patterns(self) -> Dict[str, str]:
        return {
            "pdf": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC{pmc_id}/pdf/",
            "xml": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC{pmc_id}/",
            "oa_api": "https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi?id=PMC{pmc_id}",
        }
    
    def can_handle(self, paper: Dict[str, Any]) -> bool:
        """Can handle if paper has PMC ID"""
        return bool(paper.get("pmc_id") or paper.get("pmcid"))
    
    def discover(self, paper: Dict[str, Any]) -> List[FulltextCandidate]:
        """Generate PMC URLs"""
        candidates = []
        
        pmc_id = paper.get("pmc_id") or paper.get("pmcid")
        if not pmc_id:
            return candidates
        
        # Clean PMC ID (remove 'PMC' prefix if present)
        pmc_id = pmc_id.replace("PMC", "")
        
        # PDF version - highest priority
        pdf_url = self._construct_url(self.patterns["pdf"], pmc_id=pmc_id)
        if pdf_url:
            candidates.append(FulltextCandidate(
                paper_id=paper["paper_id"],
                url=pdf_url,
                source="pmc_pdf",
                priority=10,
                confidence=0.95,
                metadata={"pmc_id": pmc_id}
            ))
        
        # HTML version - also high quality
        html_url = self._construct_url(self.patterns["xml"], pmc_id=pmc_id)
        if html_url:
            candidates.append(FulltextCandidate(
                paper_id=paper["paper_id"],
                url=html_url,
                source="pmc_html",
                priority=9,
                confidence=0.90,
                metadata={"pmc_id": pmc_id}
            ))
        
        return candidates


class UnpaywallStrategy(StructuredAPIStrategy):
    """
    Unpaywall strategy - excellent OA aggregator.
    
    Unpaywall aggregates open access locations from multiple sources.
    Requires email in config for polite API access.
    """
    name = "unpaywall"
    priority = 8
    cost = "free"
    requires_api_key = False  # Just needs email
    
    def can_handle(self, paper: Dict[str, Any]) -> bool:
        """Can handle if paper has DOI and we have email configured"""
        return bool(paper.get("doi") and self.config.get("email"))
    
    def discover(self, paper: Dict[str, Any]) -> List[FulltextCandidate]:
        """Query Unpaywall API"""
        candidates = []
        
        doi = paper.get("doi")
        email = self.config.get("email")
        
        if not doi or not email:
            return candidates
        
        # Query Unpaywall
        api_url = f"https://api.unpaywall.org/v2/{doi}?email={email}"
        data = self._make_request(api_url)
        
        if not data:
            return candidates
        
        # Get best OA location
        best_oa = data.get("best_oa_location")
        if best_oa and best_oa.get("url"):
            url = best_oa["url"]
            url_for_pdf = best_oa.get("url_for_pdf")
            
            # Prefer direct PDF if available
            if url_for_pdf:
                candidates.append(FulltextCandidate(
                    paper_id=paper["paper_id"],
                    url=url_for_pdf,
                    source="unpaywall_pdf",
                    priority=8,
                    confidence=0.85,
                    metadata={
                        "version": best_oa.get("version"),
                        "license": best_oa.get("license"),
                    }
                ))
            
            # Landing page
            candidates.append(FulltextCandidate(
                paper_id=paper["paper_id"],
                url=url,
                source="unpaywall",
                priority=7,
                confidence=0.80,
                metadata={
                    "version": best_oa.get("version"),
                    "host_type": best_oa.get("host_type"),
                }
            ))
        
        return candidates[:self.get_max_candidates()]


class CrossrefStrategy(StructuredAPIStrategy):
    """
    Crossref strategy - official DOI metadata with links.
    
    Crossref is the DOI registration agency and often has
    direct links to publisher full text.
    """
    name = "crossref"
    priority = 8
    cost = "free"
    
    def can_handle(self, paper: Dict[str, Any]) -> bool:
        """Can handle if paper has DOI"""
        return bool(paper.get("doi"))
    
    def discover(self, paper: Dict[str, Any]) -> List[FulltextCandidate]:
        """Query Crossref API for full-text links"""
        candidates = []
        
        doi = paper.get("doi")
        if not doi:
            return candidates
        
        # Query Crossref Works API
        api_url = f"https://api.crossref.org/works/{doi}"
        data = self._make_request(api_url)
        
        if not data or "message" not in data:
            return candidates
        
        message = data["message"]
        
        # Extract full-text links from 'link' array
        links = message.get("link", [])
        for link in links:
            url = link.get("URL")
            content_type = link.get("content-type", "")
            
            if not url:
                continue
            
            # Prioritize PDF links
            if "pdf" in content_type.lower():
                candidates.append(FulltextCandidate(
                    paper_id=paper["paper_id"],
                    url=url,
                    source="crossref_pdf",
                    priority=8,
                    confidence=0.75,
                    metadata={
                        "content_type": content_type,
                        "intended_application": link.get("intended-application"),
                    }
                ))
            else:
                candidates.append(FulltextCandidate(
                    paper_id=paper["paper_id"],
                    url=url,
                    source="crossref",
                    priority=7,
                    confidence=0.70,
                    metadata={"content_type": content_type}
                ))
        
        # Also check for resource links
        resource = message.get("resource", {})
        primary_url = resource.get("primary", {}).get("URL")
        if primary_url:
            candidates.append(FulltextCandidate(
                paper_id=paper["paper_id"],
                url=primary_url,
                source="crossref_resource",
                priority=6,
                confidence=0.60
            ))
        
        return candidates[:self.get_max_candidates()]


class OpenAlexStrategy(StructuredAPIStrategy):
    """
    OpenAlex strategy - comprehensive scholarly metadata.
    
    OpenAlex is a comprehensive, open catalog of scholarly papers
    with excellent OA metadata.
    """
    name = "openalex"
    priority = 9  # Very high - excellent data quality
    cost = "free"
    
    def can_handle(self, paper: Dict[str, Any]) -> bool:
        """Can handle if paper has DOI or PMID"""
        return bool(paper.get("doi") or paper.get("pmid"))
    
    def discover(self, paper: Dict[str, Any]) -> List[FulltextCandidate]:
        """Query OpenAlex API"""
        candidates = []
        
        # Construct OpenAlex ID
        doi = paper.get("doi")
        pmid = paper.get("pmid")

        if doi:
            openalex_id = f"https://doi.org/{doi}"
        elif pmid:
            openalex_id = f"pmid:{pmid}"
        else:
            return candidates
        
        # Query OpenAlex
        api_url = f"https://api.openalex.org/works/{openalex_id}"
        # Polite pool access (recommended by OpenAlex)
        email = self.config.get("email")
        if email:
            api_url += f"?mailto={email}"
        
        data = self._make_request(api_url)
        
        if not data:
            return candidates
        
        # Extract open access info
        oa_info = data.get("open_access", {})
        
        # Best OA location
        oa_url = oa_info.get("oa_url")
        if oa_url:
            is_oa = oa_info.get("is_oa", False)
            oa_status = oa_info.get("oa_status", "")
            
            candidates.append(FulltextCandidate(
                paper_id=paper["paper_id"],
                url=oa_url,
                source="openalex",
                priority=9 if is_oa else 7,
                confidence=0.85 if is_oa else 0.65,
                metadata={
                    "oa_status": oa_status,
                    "is_oa": is_oa,
                }
            ))
        
        # Check primary location
        primary_location = data.get("primary_location", {})
        landing_page = primary_location.get("landing_page_url")
        pdf_url = primary_location.get("pdf_url")
        
        if pdf_url:
            candidates.append(FulltextCandidate(
                paper_id=paper["paper_id"],
                url=pdf_url,
                source="openalex_pdf",
                priority=9,
                confidence=0.80,
            ))
        elif landing_page and landing_page != oa_url:
            candidates.append(FulltextCandidate(
                paper_id=paper["paper_id"],
                url=landing_page,
                source="openalex_landing",
                priority=6,
                confidence=0.60,
            ))
        
        # Check alternate locations
        locations = data.get("locations", [])
        for loc in locations[:2]:  # Limit to avoid too many
            loc_url = loc.get("pdf_url") or loc.get("landing_page_url")
            if loc_url and loc_url not in [c.url for c in candidates]:
                candidates.append(FulltextCandidate(
                    paper_id=paper["paper_id"],
                    url=loc_url,
                    source="openalex_alt",
                    priority=5,
                    confidence=0.50,
                    metadata={"source": loc.get("source", {}).get("display_name")}
                ))
        
        return candidates[:self.get_max_candidates()]


class COREStrategy(StructuredAPIStrategy):
    """
    CORE strategy - repository aggregator.
    
    CORE aggregates research papers from repositories worldwide.
    Requires API key (free tier available).
    """
    name = "core"
    priority = 7
    cost = "rate_limited"
    requires_api_key = True
    
    def can_handle(self, paper: Dict[str, Any]) -> bool:
        """Can handle if paper has DOI and we have API key"""
        return bool(paper.get("doi") and self.config.get("api_key"))
    
    def discover(self, paper: Dict[str, Any]) -> List[FulltextCandidate]:
        """Query CORE API"""
        candidates = []
        
        doi = paper.get("doi")
        api_key = self.config.get("api_key")
        
        if not doi or not api_key:
            return candidates
        
        # Query CORE search endpoint
        api_url = f"https://api.core.ac.uk/v3/search/works?q=doi:{doi}&limit=5"
        
        # CORE requires API key in header
        import requests
        try:
            self._rate_limit()
            response = requests.get(
                api_url,
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=10
            )
            response.raise_for_status()
            data = response.json()
        except requests.RequestException as e:
            self.logger.warning(f"CORE API request failed: {e}")
            return candidates
        
        # Extract download URLs
        results = data.get("results", [])
        for result in results:
            download_url = result.get("downloadUrl")
            if download_url:
                candidates.append(FulltextCandidate(
                    paper_id=paper["paper_id"],
                    url=download_url,
                    source="core",
                    priority=7,
                    confidence=0.70,
                    metadata={
                        "repository": result.get("publisher"),
                        "year": result.get("yearPublished"),
                    }
                ))
        
        return candidates[:self.get_max_candidates()]


# Factory function to create all structured strategies
def create_structured_strategies(config: Dict[str, Any]) -> List[StructuredAPIStrategy]:
    """
    Create all structured API strategies with configuration.
    
    Args:
        config: Dict with keys like:
            - unpaywall_email
            - openalex_email  
            - core_api_key
    
    Returns:
        List of strategy instances
    """
    strategies = []
    
    # PMC - no config needed
    strategies.append(PMCStrategy())
    
    # Unpaywall - needs email
    if config.get("unpaywall_email"):
        strategies.append(UnpaywallStrategy(config={"email": config["unpaywall_email"]}))
    
    # OpenAlex - email optional but recommended
    openalex_config = {}
    if config.get("openalex_email"):
        openalex_config["email"] = config["openalex_email"]
    strategies.append(OpenAlexStrategy(config=openalex_config))
    
    # Crossref - no config needed
    strategies.append(CrossrefStrategy())
    
    # CORE - needs API key
    if config.get("core_api_key"):
        strategies.append(COREStrategy(config={"api_key": config["core_api_key"]}))
    
    return strategies
