"""
Comprehensive Literature Review Generator for SciAI

This module generates exhaustive literature reviews covering 50-200+ papers using:
1. DISCOVERY: Find all relevant papers (broad search)
2. CLUSTERING: Group papers by sub-topic using embeddings
3. SAMPLING: Select representative papers from each cluster
4. EXTRACTION: Pull key chunks from selected papers
5. SUMMARIZATION: Generate per-cluster summaries
6. SYNTHESIS: Combine into final review

Usage:
    from research.review_generator import ReviewGenerator, ReviewConfig
    
    generator = ReviewGenerator(retriever, db_module, llm_client)
    review = generator.generate(
        topic="Nicotinic receptor mechanisms in Parkinson's neuroprotection",
        sections=["Key Findings", "Contradictory Evidence", "Research Gaps"],
    )
    
    markdown = format_review_as_markdown(review)
"""

from __future__ import annotations
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
import logging
import os

logger = logging.getLogger(__name__)


@dataclass
class ReviewConfig:
    """Configuration for review generation."""
    max_papers: int = 100
    chunks_per_paper: int = 3
    summary_depth: str = "moderate"  # brief, moderate, detailed
    
    # Clustering parameters
    min_cluster_size: int = 5
    max_clusters: int = 15
    
    # Token budgets
    tokens_per_cluster_summary: int = 1500
    tokens_final_synthesis: int = 4000
    
    # LLM settings
    provider: str = "openai"
    model: str = "gpt-4o-mini"
    temperature: float = 0.3


@dataclass  
class ReviewSection:
    """A section of the review."""
    title: str
    content: str
    papers_cited: List[str] = field(default_factory=list)
    chunk_ids: List[str] = field(default_factory=list)


@dataclass
class ClusterInfo:
    """Information about a paper cluster."""
    cluster_id: int
    label: str
    paper_count: int
    papers: List[Dict[str, Any]]
    centroid: Optional[Any] = None


@dataclass
class LiteratureReview:
    """Complete literature review output."""
    topic: str
    sections: List[ReviewSection]
    total_papers: int
    papers_analyzed: int
    clusters_found: int
    cluster_labels: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class ReviewGenerator:
    """Generate comprehensive literature reviews."""
    
    # Section-specific prompts
    SECTION_PROMPTS = {
        "Introduction & Background": """Provide background context for {topic}.
What is the current state of knowledge?
Why is this research important?
Summarize the key concepts that readers need to understand.""",

        "Methodology Overview": """Summarize the main research methodologies used to study {topic}.
What are the common experimental approaches (in vitro, in vivo, clinical)?
What animal models are used?
What are the strengths and limitations of current methods?""",

        "Key Findings": """Summarize the most important findings across these papers about {topic}.
Focus on concrete results, statistics, and conclusions that appear in multiple papers.
Group findings by sub-topic cluster when relevant.
Highlight findings with strong experimental support.""",
        
        "Supporting Evidence": """What evidence supports the main thesis about {topic}?
Include specific experimental results, clinical data, and mechanistic explanations.
Note the strength of evidence (single study vs. replicated findings).
Identify the most robust and well-replicated findings.""",
        
        "Contradictory Evidence": """What contradictions or conflicting findings exist in the research about {topic}?
Identify papers that disagree with the consensus or with each other.
Explain possible reasons for discrepancies (methodology, population, definitions, dosing).
Note which contradictions remain unresolved.""",
        
        "Research Gaps": """What gaps exist in the current research about {topic}?
What questions remain unanswered?
What methodological improvements are needed?
What populations or conditions are understudied?""",
        
        "Future Directions": """Based on these papers about {topic}, what are the most promising future research directions?
What new hypotheses emerge from synthesizing this literature?
What would be the most impactful studies to conduct next?""",

        "Clinical Implications": """What are the clinical implications of this research on {topic}?
How might these findings translate to patient care?
What are the barriers to clinical translation?
What clinical trials are ongoing or needed?""",
    }
    
    def __init__(
        self,
        retriever,
        db_module,
        llm_client,
        config: ReviewConfig = None,
    ):
        """
        Initialize the review generator.
        
        Args:
            retriever: WeavRetriever instance for vector search
            db_module: Database connection module (store.db)
            llm_client: LLM client for text generation
            config: Review configuration options
        """
        self.retriever = retriever
        self.db = db_module
        self.llm = llm_client
        self.config = config or ReviewConfig()
        
    def generate(
        self,
        topic: str,
        sections: List[str],
        include_timeline: bool = True,
    ) -> LiteratureReview:
        """
        Generate a comprehensive literature review.
        
        Args:
            topic: Main topic for the review
            sections: List of section types to include
            include_timeline: Add temporal analysis section
        
        Returns:
            LiteratureReview object with all sections
        """
        logger.info(f"Starting review generation for: {topic}")
        
        # Step 1: Discovery - Find all relevant papers
        all_papers = self._discover_papers(topic)
        logger.info(f"Discovery: Found {len(all_papers)} relevant papers")
        
        if not all_papers:
            return LiteratureReview(
                topic=topic,
                sections=[ReviewSection(
                    title="No Results",
                    content=f"No papers found for topic: {topic}",
                )],
                total_papers=0,
                papers_analyzed=0,
                clusters_found=0,
            )
        
        # Step 2: Clustering - Group by sub-topic
        clusters = self._cluster_papers(all_papers, topic)
        logger.info(f"Clustering: Created {len(clusters)} topic clusters")
        
        # Step 3: Sampling - Select representatives
        selected_papers = self._select_representatives(clusters)
        logger.info(f"Sampling: Selected {len(selected_papers)} papers for analysis")
        
        # Step 4: Extraction - Get key chunks
        paper_chunks = self._extract_key_chunks(selected_papers)
        logger.info(f"Extraction: Retrieved chunks from {len(paper_chunks)} papers")
        
        # Step 5: Per-section generation
        review_sections = []
        for section_type in sections:
            section = self._generate_section(
                section_type=section_type,
                topic=topic,
                clusters=clusters,
                paper_chunks=paper_chunks,
            )
            review_sections.append(section)
            logger.info(f"Generated section: {section_type}")
        
        # Step 6: Timeline analysis (if requested)
        if include_timeline:
            timeline_section = self._generate_timeline(all_papers, topic)
            if timeline_section.content:
                review_sections.append(timeline_section)
        
        # Build final review
        review = LiteratureReview(
            topic=topic,
            sections=review_sections,
            total_papers=len(all_papers),
            papers_analyzed=len(selected_papers),
            clusters_found=len(clusters),
            cluster_labels=[c.label for c in clusters],
            metadata={
                "config": {
                    "max_papers": self.config.max_papers,
                    "chunks_per_paper": self.config.chunks_per_paper,
                    "summary_depth": self.config.summary_depth,
                },
            }
        )
        
        return review
    
    def _discover_papers(self, topic: str) -> List[Dict]:
        """Find all potentially relevant papers."""
        # Use high k to get broad coverage
        chunks = self.retriever.search_chunks(
            topic, 
            k=self.config.max_papers * 5,  # Over-retrieve for deduplication
        )
        
        # Deduplicate by PMID and collect paper info
        seen_pmids = set()
        papers = []
        for chunk in chunks:
            pmid = chunk.get("pmid")
            if pmid and pmid not in seen_pmids:
                seen_pmids.add(pmid)
                papers.append({
                    "pmid": str(pmid),
                    "title": chunk.get("title", ""),
                    "similarity": chunk.get("similarity", chunk.get("score", 0)),
                    "chunk_preview": chunk.get("text", "")[:300],
                })
        
        # Sort by similarity, take top N
        papers.sort(key=lambda x: x.get("similarity", 0), reverse=True)
        return papers[:self.config.max_papers]
    
    def _cluster_papers(self, papers: List[Dict], topic: str) -> List[ClusterInfo]:
        """
        Cluster papers into sub-topics using embeddings.
        
        Uses k-means on paper preview embeddings to find natural groupings.
        """
        if len(papers) < self.config.min_cluster_size * 2:
            # Too few papers for meaningful clustering
            return [ClusterInfo(
                cluster_id=0,
                label=topic,
                paper_count=len(papers),
                papers=papers,
            )]
        
        try:
            from sklearn.cluster import KMeans
            import numpy as np
            
            # Get embeddings for each paper's preview text
            texts = [p.get("chunk_preview", p.get("title", "")) for p in papers]
            
            # Use retriever's embedding model
            embeddings = self.retriever.embed_model.encode(texts)
            
            # Determine optimal cluster count
            n_clusters = min(
                max(2, len(papers) // self.config.min_cluster_size),
                self.config.max_clusters
            )
            
            # Cluster
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            labels = kmeans.fit_predict(embeddings)
            
            # Group papers by cluster
            clusters = []
            for i in range(n_clusters):
                cluster_papers = [p for p, l in zip(papers, labels) if l == i]
                if cluster_papers:
                    # Generate cluster label
                    sample_titles = [p.get("title", "") for p in cluster_papers[:5] if p.get("title")]
                    label = self._generate_cluster_label(sample_titles, topic)
                    
                    clusters.append(ClusterInfo(
                        cluster_id=i,
                        label=label,
                        paper_count=len(cluster_papers),
                        papers=cluster_papers,
                        centroid=kmeans.cluster_centers_[i],
                    ))
            
            # Sort clusters by size (largest first)
            clusters.sort(key=lambda x: x.paper_count, reverse=True)
            return clusters
            
        except ImportError:
            logger.warning("sklearn not available, skipping clustering")
            return [ClusterInfo(
                cluster_id=0,
                label=topic,
                paper_count=len(papers),
                papers=papers,
            )]
        except Exception as e:
            logger.error(f"Clustering failed: {e}")
            return [ClusterInfo(
                cluster_id=0,
                label=topic,
                paper_count=len(papers),
                papers=papers,
            )]
    
    def _generate_cluster_label(self, titles: List[str], main_topic: str) -> str:
        """Generate a descriptive label for a cluster."""
        if not titles:
            return "General"
        
        prompt = f"""Given these paper titles from a literature review about "{main_topic}":

{chr(10).join(f'- {t}' for t in titles[:5])}

Generate a short (3-6 word) descriptive label for this sub-topic cluster.
Return ONLY the label, no explanation or quotes."""
        
        try:
            response = self.llm.chat(prompt, temperature=0.3, max_tokens=50)
            return response.strip().strip('"\'').strip()
        except Exception as e:
            logger.warning(f"Failed to generate cluster label: {e}")
            return f"Cluster ({len(titles)} papers)"
    
    def _select_representatives(self, clusters: List[ClusterInfo]) -> List[Dict]:
        """Select representative papers from each cluster."""
        selected = []
        
        # Calculate total budget
        total_budget = min(
            self.config.max_papers // 2,
            sum(c.paper_count for c in clusters)
        )
        total_papers = sum(c.paper_count for c in clusters)
        
        for cluster in clusters:
            # Proportional allocation with minimum of 2 per cluster
            if total_papers > 0:
                allocation = max(2, int(total_budget * cluster.paper_count / total_papers))
            else:
                allocation = 2
            
            # Take top papers by similarity
            cluster_papers = sorted(
                cluster.papers, 
                key=lambda x: x.get("similarity", 0), 
                reverse=True
            )[:allocation]
            
            # Add cluster info to each paper
            for p in cluster_papers:
                p["cluster_id"] = cluster.cluster_id
                p["cluster_label"] = cluster.label
            
            selected.extend(cluster_papers)
        
        return selected
    
    def _extract_key_chunks(self, papers: List[Dict]) -> Dict[str, Dict]:
        """Extract key chunks for each selected paper."""
        paper_chunks = {}
        
        for paper in papers:
            pmid = paper.get("pmid")
            if not pmid:
                continue
            
            # Search for chunks from this specific paper
            try:
                # Try to get chunks by PMID filter
                chunks = self._get_chunks_by_pmid(pmid)
                
                if not chunks:
                    # Fallback: use the preview we already have
                    chunks = [{
                        "text": paper.get("chunk_preview", ""),
                        "pmid": pmid,
                    }]
                
                paper_chunks[pmid] = {
                    "paper": paper,
                    "chunks": chunks[:self.config.chunks_per_paper],
                }
            except Exception as e:
                logger.warning(f"Failed to extract chunks for PMID {pmid}: {e}")
        
        return paper_chunks
    
    def _get_chunks_by_pmid(self, pmid: str) -> List[Dict]:
        """Get chunks for a specific PMID."""
        # This would ideally use a filtered Weaviate query
        # For now, we'll use a keyword search that includes the PMID
        try:
            # Search with PMID as query to find related chunks
            chunks = self.retriever.search_chunks(f"PMID {pmid}", k=self.config.chunks_per_paper * 2)
            # Filter to only chunks from this PMID
            return [c for c in chunks if str(c.get("pmid")) == str(pmid)]
        except:
            return []
    
    def _generate_section(
        self,
        section_type: str,
        topic: str,
        clusters: List[ClusterInfo],
        paper_chunks: Dict[str, Dict],
    ) -> ReviewSection:
        """Generate a specific section of the review."""
        
        # Get prompt template
        prompt_template = self.SECTION_PROMPTS.get(
            section_type, 
            f"Analyze these papers regarding: {section_type} for {topic}"
        )
        
        # Build context from paper chunks (organized by cluster)
        context_parts = []
        papers_cited = []
        chunk_ids = []
        
        # Group chunks by cluster for better organization
        cluster_contexts = {}
        for pmid, data in paper_chunks.items():
            paper = data["paper"]
            cluster_label = paper.get("cluster_label", "General")
            
            if cluster_label not in cluster_contexts:
                cluster_contexts[cluster_label] = []
            
            chunk_text = f"\n--- PMID {pmid}: {paper.get('title', 'No title')} ---\n"
            for chunk in data["chunks"]:
                chunk_text += chunk.get("text", "") + "\n"
                chunk_ids.append(chunk.get("chunk_id", pmid))
            
            cluster_contexts[cluster_label].append(chunk_text)
            papers_cited.append(pmid)
        
        # Build organized context
        for cluster_label, texts in cluster_contexts.items():
            context_parts.append(f"\n\n=== CLUSTER: {cluster_label} ===\n")
            context_parts.extend(texts[:10])  # Limit per cluster
        
        context = "".join(context_parts)
        
        # Truncate context to fit in LLM context window (rough estimate)
        max_context_chars = 40000  # ~10k tokens
        if len(context) > max_context_chars:
            context = context[:max_context_chars] + "\n\n[Context truncated...]"
        
        # Generate section
        full_prompt = f"""{prompt_template.format(topic=topic)}

Cluster overview:
{chr(10).join(f'- {c.label}: {c.paper_count} papers' for c in clusters)}

Research excerpts (organized by cluster):
{context}

Instructions:
- Cite PMIDs when making specific claims (e.g., "PMID 12345678 found that...")
- Be comprehensive but focused on this section's purpose
- Note when findings are from single studies vs. replicated across multiple papers
- Highlight the most significant findings"""
        
        try:
            content = self.llm.chat(
                full_prompt, 
                temperature=self.config.temperature,
                max_tokens=self.config.tokens_per_cluster_summary,
            )
        except Exception as e:
            logger.error(f"Failed to generate section {section_type}: {e}")
            content = f"Error generating section: {e}"
        
        return ReviewSection(
            title=section_type,
            content=content,
            papers_cited=list(set(papers_cited)),
            chunk_ids=chunk_ids,
        )
    
    def _generate_timeline(self, papers: List[Dict], topic: str) -> ReviewSection:
        """Generate temporal analysis of research evolution."""
        # Get year data from database
        try:
            pmids = [p.get("pmid") for p in papers if p.get("pmid")]
            if not pmids:
                return ReviewSection(title="Research Timeline", content="")
            
            # Query database for publication years
            placeholders = ",".join(["%s"] * len(pmids))
            sql = f"""
                SELECT year, COUNT(*) as count
                FROM pubmed.papers
                WHERE pmid IN ({placeholders})
                GROUP BY year
                ORDER BY year
            """
            
            with self.db.connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql, pmids)
                    year_data = cur.fetchall()
            
            if not year_data:
                return ReviewSection(title="Research Timeline", content="")
            
            # Format timeline
            timeline_text = f"**Research on {topic} - Temporal Distribution**\n\n"
            timeline_text += "| Year | Papers |\n|------|--------|\n"
            for year, count in year_data:
                if year:
                    timeline_text += f"| {year} | {count} |\n"
            
            # Add trend analysis
            years = [y[0] for y in year_data if y[0]]
            counts = [y[1] for y in year_data if y[0]]
            
            if len(years) >= 3:
                recent_avg = sum(counts[-3:]) / 3
                early_avg = sum(counts[:3]) / 3 if len(counts) >= 6 else counts[0]
                
                if recent_avg > early_avg * 1.5:
                    timeline_text += "\n**Trend:** Research activity has increased significantly in recent years."
                elif recent_avg < early_avg * 0.5:
                    timeline_text += "\n**Trend:** Research activity has decreased in recent years."
                else:
                    timeline_text += "\n**Trend:** Research activity has remained relatively stable."
            
            return ReviewSection(
                title="Research Timeline",
                content=timeline_text,
                papers_cited=[],
            )
            
        except Exception as e:
            logger.error(f"Failed to generate timeline: {e}")
            return ReviewSection(title="Research Timeline", content="")


def format_review_as_markdown(review: LiteratureReview) -> str:
    """Format a LiteratureReview as markdown document."""
    lines = [
        f"# Literature Review: {review.topic}",
        "",
        f"**Papers Analyzed:** {review.papers_analyzed} of {review.total_papers} relevant papers",
        f"**Topic Clusters:** {review.clusters_found}",
        "",
    ]
    
    if review.cluster_labels:
        lines.append("**Clusters identified:**")
        for label in review.cluster_labels:
            lines.append(f"- {label}")
        lines.append("")
    
    lines.append("---")
    lines.append("")
    
    # Table of contents
    lines.append("## Table of Contents")
    lines.append("")
    for i, section in enumerate(review.sections, 1):
        anchor = section.title.lower().replace(" ", "-").replace("&", "and")
        lines.append(f"{i}. [{section.title}](#{anchor})")
    lines.append("")
    lines.append("---")
    lines.append("")
    
    # Sections
    for section in review.sections:
        lines.append(f"## {section.title}")
        lines.append("")
        lines.append(section.content)
        lines.append("")
        
        if section.papers_cited:
            cited_count = len(section.papers_cited)
            if cited_count <= 10:
                lines.append(f"*Papers cited: {', '.join(section.papers_cited)}*")
            else:
                lines.append(f"*Papers cited: {cited_count} papers (see References)*")
        lines.append("")
        lines.append("---")
        lines.append("")
    
    # Bibliography
    lines.append("## References")
    lines.append("")
    all_pmids = set()
    for section in review.sections:
        all_pmids.update(section.papers_cited)
    
    for i, pmid in enumerate(sorted(all_pmids), 1):
        lines.append(f"{i}. PMID: {pmid}")
    
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append(f"*Generated by SciAI Review Generator*")
    
    return "\n".join(lines)


# ============================================================================
# TOKEN BUDGET UTILITIES
# ============================================================================

def estimate_token_budget(
    num_papers: int,
    chunks_per_paper: int = 3,
    avg_chunk_tokens: int = 750,
    model_context_limit: int = 128000,
    reserve_for_response: int = 4000,
) -> Dict[str, Any]:
    """
    Estimate token usage for a review.
    
    Returns:
        Dictionary with budget analysis
    """
    total_chunk_tokens = num_papers * chunks_per_paper * avg_chunk_tokens
    available_context = model_context_limit - reserve_for_response
    
    fits_in_context = total_chunk_tokens <= available_context
    
    if not fits_in_context:
        max_papers = available_context // (chunks_per_paper * avg_chunk_tokens)
        recommended_approach = "hierarchical_summarization"
    else:
        max_papers = num_papers
        recommended_approach = "single_pass"
    
    return {
        "requested_papers": num_papers,
        "chunks_per_paper": chunks_per_paper,
        "estimated_tokens": total_chunk_tokens,
        "context_limit": model_context_limit,
        "available_for_content": available_context,
        "fits_in_context": fits_in_context,
        "max_papers_single_pass": max_papers,
        "recommended_approach": recommended_approach,
        "overflow_tokens": max(0, total_chunk_tokens - available_context),
    }


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    print("Review Generator Module")
    print("=" * 60)
    print("Usage:")
    print("  from research.review_generator import ReviewGenerator, ReviewConfig")
    print("  generator = ReviewGenerator(retriever, db_module, llm_client)")
    print("  review = generator.generate('Nicotine neuroprotection', ['Key Findings'])")
    print("  print(format_review_as_markdown(review))")