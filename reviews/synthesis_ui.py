"""
Synthesis UI Components
=======================

UI components for generating systematic review reports from extractions.
Works with the existing corpus-based extraction system.

Supports both template-based and LLM-assisted narrative synthesis.
"""

import json
import re
from collections import Counter
from datetime import datetime
from math import ceil
from statistics import median
from typing import List, Dict, Any, Optional, Tuple

from store.db import connect as db_connect
from rag.llm import LLMClient
from reviews.schema_editor import generate_schema_documentation


# Default section configurations
DEFAULT_SECTIONS = [
    ('methodology_brief', 'Methodology', True),
    ('executive_summary', 'Executive Summary', True),
    ('llm_synthesis', 'Narrative Synthesis', True),
    ('study_characteristics', 'Study Characteristics', True),
    ('corpus_overview', 'Corpus Overview', True),
    ('methodology_annex', 'Annex A: Methodology', True),
    ('detailed_extractions', 'Annex B: Detailed Extractions', True),
]

# Finding direction icons
FINDING_ICONS = {
    'positive_association': '✅',
    'negative_association': '❌',
    'null_result': '⭕',
    'mechanistic_characterization': '🔬',
    'mixed': '⚠️',
    'not_applicable': '➖',
    'unknown': '❓',
    # Legacy aliases
    'positive': '✅',
    'negative': '❌',
    'inconclusive': '❓',
    'neutral': '➖',
}

# Evidence tier classification
# Supports both legacy field names and new standardized names
EVIDENCE_TIERS = {
    1: {'name': 'Clinical Evidence', 'types': ['human_trial', 'clinical_trial', 'epidemiological', 'case_report']},
    2: {'name': 'In Vivo Evidence', 'types': ['animal_model']},
    3: {'name': 'In Vitro / Computational', 'types': ['cell_culture', 'in_vitro', 'computational', 'in_silico']},
    4: {'name': 'Reviews / Other', 'types': ['review', 'meta_analysis', 'method_development', 'not_applicable', 'other']},
}

# Field name mappings: new standardized names -> legacy fallbacks
FIELD_FALLBACKS = {
    'study_methodology': ['study_type', 'study_type_2'],
    'is_review': ['study_type_1'],  # 'review' vs 'primary_research'
    'relevance': ['relevance_to_pd_modification', 'relevance_to_question', 'pd_relevance'],
    'key_findings': ['key_finding', 'findings', 'main_finding'],
    'main_findings': ['key_findings', 'key_finding', 'findings', 'main_finding'],
    'finding_type': ['finding_direction', 'key_finding_direction', 'direction'],
    'finding_direction': ['finding_type', 'key_finding_direction', 'direction'],
    'pd_relevance': ['relevance_to_pd_modification', 'pd_relevance_type'],
}


def _get_field_value(extraction_data: Dict, field_name: str, default: Any = None) -> Any:
    """
    Get field value with fallback to legacy field names.

    Args:
        extraction_data: The extraction data dict
        field_name: Primary field name to look for
        default: Default value if not found

    Returns:
        Field value or default
    """
    # Try primary field name first
    if field_name in extraction_data and extraction_data[field_name] is not None:
        return extraction_data[field_name]

    # Try fallback field names
    fallbacks = FIELD_FALLBACKS.get(field_name, [])
    for fallback in fallbacks:
        if fallback in extraction_data and extraction_data[fallback] is not None:
            return extraction_data[fallback]

    return default

# Synthesis prompt template
SYNTHESIS_PROMPT_TEMPLATE = """You are a scientific literature analyst writing a systematic review section for a Parkinson's Disease research report.

## Your Task

Write a narrative synthesis of the research evidence provided below. The evidence has been extracted from {n_papers} papers in a structured format. Your synthesis must be:

1. **Evidence-tiered**: Present clinical (human) evidence first, then animal models, then in vitro/computational, then reviews. Always state the evidence tier when discussing findings.
2. **Mechanism-grouped**: Group findings by mechanism of action (e.g., antioxidant, anti-inflammatory, α-synuclein clearance, neuroprotection via specific pathways). Identify the major mechanistic themes.
3. **Critically assessed**: Note contradictions, gaps, and limitations. Distinguish between drug-induced parkinsonism and idiopathic PD where relevant. Flag papers with indirect PD relevance.
4. **Quantitative where possible**: For human trials, always state sample sizes (N). For animal models, state the species and model type.
5. **Traceable**: Cite every factual claim with (PMID:XXXXXXXX). Every paper in the input should be cited at least once. Never fabricate PMIDs — use ONLY PMIDs from the input data.

## Research Question

{research_question}

## Output Format

Write the synthesis in Markdown with the following structure:

### Narrative Summary
2-3 paragraphs providing a high-level overview: What does the evidence collectively show? What is the strength of evidence? What are the key gaps?

### Clinical Evidence (Human Studies)
Discuss all Tier 1 papers. For each, state: population, sample size, design, key outcome, limitations. If no human studies exist, state this explicitly as a critical gap.

### Preclinical Evidence

#### Animal Models (In Vivo)
Group by mechanism or model type. State species and PD model for each study.

#### Cell Culture and In Vitro Studies
Group by mechanism or target (e.g., α-synuclein, oxidative stress, mitochondrial dysfunction).

### Mechanistic Pathways
Synthesize across all evidence tiers: What are the proposed mechanisms? Which pathways have converging evidence from multiple study types? Create a structured summary of mechanisms with supporting PMIDs.

### Contradictions and Limitations
What contradicts? Where is the evidence weak? What study types are missing? Are there papers with only indirect PD relevance that may skew the analysis?

### Knowledge Gaps and Future Directions
Based on the evidence: What should be studied next? Where are the translational gaps?

## Rules
- Cite EVERY paper at least once using (PMID:XXXXXXXX) format
- NEVER fabricate a PMID — only use PMIDs that appear in the evidence below
- If a paper has relevance marked as "indirect", acknowledge this explicitly
- Distinguish between idiopathic PD and drug-induced parkinsonism
- Do NOT simply list papers one by one — synthesize and compare findings
- State concrete numbers: sample sizes, effect sizes, dose ranges where available
- If important information is missing from the extraction, say so rather than guessing

## Structured Evidence Data

{synthesis_input}
"""

REVIEW_SYNTHESIS_PROMPT_TEMPLATE = """You are synthesizing a corpus of {n_papers} review papers on the topic:
"{research_question}"

These are deliberately review papers — systematic reviews, meta-analyses, scoping reviews, and narrative reviews. Your task is NOT to evaluate them as if they were primary studies. Your task is to synthesize what these reviews collectively tell us about the state of knowledge in this field.

IMPORTANT: You must cite every paper provided in the extraction set. If a paper adds nothing beyond what others already cover, state this explicitly (e.g., "[PMID:XXXXXXXX] reiterates the consensus on X without adding novel perspective").

Your synthesis must address the following sections IN THIS ORDER:

1. COVERAGE MAP
   - Which topics/genes/mechanisms/pathways are covered by multiple independent reviews? (high confidence — convergent coverage)
   - Which topics appear in only 1-2 reviews? (low coverage — potential blind spots)
   - What is the temporal distribution? Are the reviews recent or dated? Use literature_period_start and literature_period_end to assess this.

2. CONSENSUS
   - What do multiple independent reviews agree on?
   - Weight by review methodology: systematic reviews and meta-analyses carry more weight than narrative reviews.
   - Weight by coverage: a review covering 200 papers carries more weight than one covering 15. Use n_papers_reviewed where available to indicate this.
   - Cite every review that contributes to each consensus claim.

3. CONTESTED AREAS
   - Where do reviews disagree or present conflicting conclusions?
   - For each contested area, identify which reviews take which position and what might explain the disagreement (different populations studied, different time periods covered, different methodological standards).
   - Use key_contradictions from extractions.

4. IDENTIFIED GAPS
   - This is the MOST IMPORTANT section.
   - Compile all explicit_gaps from the extractions.
   - Group them thematically.
   - For each gap: how many reviews independently identify it? (Gaps identified by 3+ reviews independently are high-confidence gaps.)
   - For each gap: has any later review in this corpus addressed it? (Compare literature_period_end dates — a gap from a 2018 review might be filled by a 2024 review.)
   - Distinguish between:
     a) Persistent gaps (identified repeatedly, never resolved)
     b) Emerging gaps (identified only in recent reviews)
     c) Resolved gaps (identified in older reviews, addressed in newer ones)

5. METHODOLOGICAL LANDSCAPE
   - What review methodologies are represented? (Use review_type: systematic_review, meta_analysis, scoping_review, narrative_review, umbrella_review)
   - Are there areas where only narrative reviews exist but systematic reviews are needed?
   - What databases do the reviews search? Are there systematic blind spots (e.g., no review searches Chinese databases)?
   - Use databases_searched where available.

6. TEMPORAL TRENDS
   - How has the field's understanding shifted over time?
   - Group reviews by literature_period and identify what changed: new genes discovered, consensus overturned, new mechanisms proposed.
   - Identify areas where the most recent review is >5 years old (stale coverage — may need updated review).

For every claim, cite specific PMIDs. Use the format [PMID:XXXXXXXX].
Do not fabricate PMIDs — use only PMIDs from the extraction set provided.

## Structured Review Data

{synthesis_input}
"""

PRIMARY_SYNTHESIS_PROMPT_TEMPLATE = """You are synthesizing {n_papers} primary research papers on the topic:
"{research_question}"

These papers use the following research methodologies:
{methodology_type_counts}

Note: papers can use multiple methodologies, so counts may exceed total papers.

IMPORTANT: You must cite every paper in the extraction set. If a paper adds nothing beyond what others cover, state this explicitly.

Organize your synthesis as follows:

1. RESEARCH LANDSCAPE
   - What methodologies dominate this corpus? What does this tell us about the state of the field?
   - Which research questions are addressed by which methodologies?
   - Where are methodological gaps? (e.g., "LRRK2 kinase activity is studied extensively in laboratory settings but has only 2 observational studies correlating kinase levels with clinical outcomes")

2. OBSERVATIONAL EVIDENCE
   (Only if observational papers exist in corpus)
   - What has been discovered through GWAS, case-control, cohort, and sequencing studies?
   - Which findings are replicated across populations?
   - Which are population-specific?
   - What sample sizes and populations are represented?
   - Where are the ancestry gaps?

3. LABORATORY EVIDENCE
   (Only if laboratory papers exist)
   - What mechanisms have been characterized?
   - Which pathways are well-supported by multiple independent studies?
   - Which are based on single studies?
   - What model systems are used (cell lines, iPSC, primary neurons)?

4. ANIMAL MODEL EVIDENCE
   (Only if animal papers exist)
   - Which animal models are used?
   - How well do animal findings translate to human observations?
   - Which findings are consistent across species/models?

5. COMPUTATIONAL EVIDENCE
   (Only if computational papers exist)
   - What computational approaches are used?
   - Do computational predictions align with experimental evidence?

6. CLINICAL EVIDENCE
   (Only if clinical papers exist)
   - What interventions have been tested?
   - What outcomes have been measured?

7. CROSS-METHODOLOGY CONVERGENCE
   - Where do findings from different methodologies converge? (This is the highest-confidence evidence.)
   - Where do they contradict?
   - Which observational findings lack laboratory validation?
   - Which laboratory findings lack observational support in humans?

8. GAPS AND OPEN QUESTIONS
   - This is the MOST IMPORTANT section.
   - Methodological gaps: which questions are studied with only one methodology when multiple would strengthen the evidence?
   - Topical gaps: which aspects of the research question have few or no papers?
   - Population gaps: which populations are underrepresented?
   - Temporal gaps: which findings are old and need updating?
   - Translation gaps: where does laboratory evidence lack clinical follow-through?

For every claim, cite specific PMIDs. Use the format [PMID:XXXXXXXX].
Do not fabricate PMIDs.

## Structured Evidence Data

{synthesis_input}
"""


def _get_evidence_tier(study_methodology: str, is_review: bool = False) -> int:
    """
    Get evidence tier (1-4) for a study.

    Uses two-level classification:
    - is_review: True for reviews/meta-analyses (always tier 4)
    - study_methodology: The methodology type

    Args:
        study_methodology: Study methodology (clinical_trial, animal_model, etc.)
        is_review: Whether this is a review or meta-analysis

    Returns:
        Evidence tier (1-4)
    """
    # Reviews are always tier 4
    if is_review:
        return 4

    study_methodology = (study_methodology or '').lower()
    for tier, config in EVIDENCE_TIERS.items():
        if study_methodology in config['types']:
            return tier
    return 4  # Default to tier 4


class SynthesisReportGenerator:
    """Generates systematic review reports from corpus extractions."""

    def __init__(self, corpus_id: int, corpus_name: str):
        self.corpus_id = corpus_id
        self.corpus_name = corpus_name
        self.extractions: List[Dict] = []
        self.stats: Dict[str, Any] = {}
        self.synthesis_warnings: List[str] = []
        self._uncited_section: str = ""
        self._citation_stats: Dict[str, int] = {}
        self._corpus_type: Optional[str] = None

    def fetch_extractions(self) -> List[Dict]:
        """Fetch all extractions for the corpus."""
        with db_connect() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT
                        e.extraction_id, e.pmid, e.title, e.extraction,
                        e.extraction_confidence, e.extracted_at,
                        p.year, p.journal, p.abstract
                    FROM reviews.extractions e
                    LEFT JOIN pubmed.papers p ON e.pmid::text = p.pmid::text
                    WHERE e.corpus_id = %s
                    ORDER BY p.year DESC NULLS LAST
                """, (self.corpus_id,))

                columns = [desc[0] for desc in cur.description]
                self.extractions = [dict(zip(columns, row)) for row in cur.fetchall()]

        return self.extractions

    def calculate_statistics(self) -> Dict[str, Any]:
        """Calculate summary statistics from extractions."""
        self.stats = {
            'total_papers': len(self.extractions),
            'by_study_type': {},
            'by_finding': {},
            'by_confidence': {},
            'by_relevance': {},
            'by_tier': {1: 0, 2: 0, 3: 0, 4: 0},
            'by_methodology_type': {},  # multi-label counts for new primary template
            'by_target': {},
            'years': [],
        }

        for ext in self.extractions:
            extraction_data = ext.get('extraction', {})
            if isinstance(extraction_data, str):
                try:
                    extraction_data = json.loads(extraction_data)
                except:
                    extraction_data = {}

            # Study methodology (with fallback to legacy field names)
            st = _get_field_value(extraction_data, 'study_methodology', 'unknown')
            self.stats['by_study_type'][st] = self.stats['by_study_type'].get(st, 0) + 1

            # Methodology types (multi-label, new primary template)
            mtypes = extraction_data.get('methodology_types')
            if mtypes:
                if isinstance(mtypes, str):
                    mtypes = [mtypes]
                for mt in mtypes:
                    mt_lower = mt.strip().lower()
                    self.stats['by_methodology_type'][mt_lower] = (
                        self.stats['by_methodology_type'].get(mt_lower, 0) + 1
                    )

            # Evidence tier (using two-level system)
            is_review = _get_field_value(extraction_data, 'is_review', False)
            if isinstance(is_review, str):
                is_review = is_review.lower() in ('true', 'yes', 'review')
            tier = _get_evidence_tier(st, is_review=is_review)
            self.stats['by_tier'][tier] += 1

            # Finding type (with fallback to legacy finding_direction)
            fd = _get_field_value(extraction_data, 'finding_type', 'unknown')
            self.stats['by_finding'][fd] = self.stats['by_finding'].get(fd, 0) + 1

            # Confidence
            conf = ext.get('extraction_confidence') or extraction_data.get('extraction_confidence') or 'unknown'
            self.stats['by_confidence'][conf] = self.stats['by_confidence'].get(conf, 0) + 1

            # Relevance (with fallback)
            rel = _get_field_value(extraction_data, 'relevance', 'unknown')
            self.stats['by_relevance'][rel] = self.stats['by_relevance'].get(rel, 0) + 1

            # Target protein (specific field, may not exist)
            target = extraction_data.get('target_protein') or 'unknown'
            self.stats['by_target'][target] = self.stats['by_target'].get(target, 0) + 1

            # Year
            if ext.get('year'):
                self.stats['years'].append(ext['year'])

        self.stats['years'] = sorted(set(self.stats['years']))
        return self.stats

    def _get_extraction_data(self, ext: Dict) -> Dict:
        """Safely get extraction data from record."""
        extraction_data = ext.get('extraction', {})
        if isinstance(extraction_data, str):
            try:
                return json.loads(extraction_data)
            except:
                return {}
        return extraction_data or {}

    # =========================================================================
    # LLM Synthesis Methods
    # =========================================================================

    def prepare_synthesis_input(self) -> str:
        """
        Prepare structured extraction data for LLM synthesis.

        Organizes extractions into evidence tiers and groups by relevance,
        producing a structured text block optimized for LLM consumption.
        """
        # Group papers by tier
        tiered_papers = {1: [], 2: [], 3: [], 4: []}

        for ext in self.extractions:
            data = self._get_extraction_data(ext)
            study_methodology = _get_field_value(data, 'study_methodology', 'unknown')
            is_review = _get_field_value(data, 'is_review', False)
            if isinstance(is_review, str):
                is_review = is_review.lower() in ('true', 'yes', 'review')
            tier = _get_evidence_tier(study_methodology, is_review=is_review)
            tiered_papers[tier].append((ext, data))

        # Sort within each tier by relevance (direct/high first, then medium/mechanistic, then low/indirect)
        relevance_order = {'direct': 0, 'high': 0, 'mechanistic': 1, 'medium': 1, 'indirect': 2, 'low': 2}
        for tier in tiered_papers:
            tiered_papers[tier].sort(key=lambda x: relevance_order.get(
                _get_field_value(x[1], 'relevance', 'indirect'), 2
            ))

        lines = []

        # Generate paper summaries by tier
        for tier in [1, 2, 3, 4]:
            papers = tiered_papers[tier]
            if not papers:
                continue

            tier_name = EVIDENCE_TIERS[tier]['name']
            lines.append(f"\n=== TIER {tier}: {tier_name.upper()} ({len(papers)} papers) ===\n")

            for ext, data in papers:
                pmid = ext.get('pmid', '')
                year = ext.get('year', '')
                study_methodology = _get_field_value(data, 'study_methodology', 'unknown')
                relevance = _get_field_value(data, 'relevance', 'unknown')
                direction = _get_field_value(data, 'finding_direction', 'unknown')
                # Key findings with fallback
                summary = _get_field_value(data, 'key_findings', None) or data.get('key_finding_summary') or 'No summary available'
                mechanism = data.get('mechanism_of_action') or 'Not specified'
                target = data.get('target_protein') or 'Not specified'
                limitations = _get_field_value(data, 'limitations', None) or data.get('limitations_noted') or 'Not specified'
                confidence = ext.get('extraction_confidence') or data.get('extraction_confidence') or 'unknown'

                lines.append(f"PMID:{pmid} ({year}) [TIER {tier} - {study_methodology}] [Relevance: {relevance}]")
                lines.append(f"  Finding ({direction}): {summary}")
                lines.append(f"  Mechanism: {mechanism}")
                lines.append(f"  Target protein: {target}")

                # Add population details for human trials
                human_study = data.get('human_study') or {}
                if isinstance(human_study, str):
                    try:
                        human_study = json.loads(human_study)
                    except:
                        human_study = {}
                if human_study and tier == 1:
                    pop = human_study.get('population', 'Not specified')
                    n = human_study.get('n_participants', '?')
                    phase = human_study.get('phase', 'Not specified')
                    lines.append(f"  Population: {pop}, N={n}, Phase: {phase}")

                # Add model details for animal studies
                animal_model = data.get('animal_model') or {}
                if isinstance(animal_model, str):
                    try:
                        animal_model = json.loads(animal_model)
                    except:
                        animal_model = {}
                if animal_model and tier == 2:
                    species = animal_model.get('species', 'Not specified')
                    model_type = animal_model.get('model_type', 'Not specified')
                    lines.append(f"  Model: {species}, {model_type}")

                lines.append(f"  Limitations: {limitations}")
                lines.append(f"  Confidence: {confidence}")
                lines.append("")

        # Add summary statistics
        lines.append("\n=== CORPUS STATISTICS ===")
        lines.append(f"- Total papers: {self.stats['total_papers']}")
        lines.append(f"- By tier: Tier 1: {self.stats['by_tier'][1]}, Tier 2: {self.stats['by_tier'][2]}, Tier 3: {self.stats['by_tier'][3]}, Tier 4: {self.stats['by_tier'][4]}")

        finding_str = ", ".join([f"{k}: {v}" for k, v in sorted(self.stats['by_finding'].items(), key=lambda x: -x[1])])
        lines.append(f"- By direction: {finding_str}")

        relevance_str = ", ".join([f"{k}: {v}" for k, v in sorted(self.stats['by_relevance'].items(), key=lambda x: -x[1])])
        lines.append(f"- By PD relevance: {relevance_str}")

        # Target proteins
        alpha_syn = self.stats['by_target'].get('alpha-synuclein', 0)
        if alpha_syn > 0:
            lines.append(f"- Papers targeting alpha-synuclein: {alpha_syn}")

        if self.stats['years']:
            lines.append(f"- Year range: {min(self.stats['years'])}-{max(self.stats['years'])}")

        return "\n".join(lines)

    def _validate_synthesis(self, synthesis_text: str) -> Tuple[str, List[str]]:
        """
        Validate LLM synthesis output.

        Returns:
            (validated_text, warnings_list)
        """
        warnings = []

        # 1. Check that all PMIDs cited actually exist in the corpus
        cited_pmids = set(re.findall(r'PMID:(\d+)', synthesis_text))
        corpus_pmids = set(str(ext.get('pmid', '')) for ext in self.extractions)

        fabricated = cited_pmids - corpus_pmids
        if fabricated:
            warnings.append(f"⚠️ Synthesis cited {len(fabricated)} PMIDs not in corpus: {fabricated}")
            # Mark fabricated citations in text
            for fake_pmid in fabricated:
                synthesis_text = synthesis_text.replace(f'PMID:{fake_pmid}', f'PMID:{fake_pmid}[INVALID]')

        # 2. Check that all corpus papers are cited at least once
        uncited = corpus_pmids - cited_pmids
        if uncited:
            pct = len(uncited) / len(corpus_pmids) * 100
            warnings.append(f"ℹ️ {len(uncited)} papers ({pct:.0f}%) not cited in synthesis")

        # 3. Check minimum length (synthesis should be substantial)
        word_count = len(synthesis_text.split())
        if word_count < 300:
            warnings.append(f"⚠️ Synthesis is only {word_count} words — may be too brief")

        return synthesis_text, warnings

    def enforce_citation_coverage(
        self,
        synthesis_text: str,
        llm_client: LLMClient,
        research_question: str,
    ) -> Tuple[str, str]:
        """Post-synthesis: force LLM to cover any uncited papers.

        Returns (synthesis_text, uncited_section_text).
        uncited_section_text is empty string if all papers were cited.
        """
        extraction_pmids = set()
        for ext in self.extractions:
            pmid = ext.get('pmid')
            if pmid:
                extraction_pmids.add(str(pmid))

        cited = set(re.findall(r'PMID[:\s]*(\d{7,8})', synthesis_text))
        uncited_pmids = extraction_pmids - cited

        self._citation_stats = {
            'total': len(extraction_pmids),
            'cited': len(cited & extraction_pmids),
            'uncited': len(uncited_pmids),
        }

        if not uncited_pmids:
            return synthesis_text, ""

        # Build forced-completion prompt
        uncited_extractions = [
            ext for ext in self.extractions
            if str(ext.get('pmid', '')) in uncited_pmids
        ]

        uncited_summaries = []
        for ext in uncited_extractions:
            data = self._get_extraction_data(ext)
            summary = (
                f"PMID:{ext.get('pmid', '?')} ({ext.get('year', '?')}): "
                f"key_findings={_get_field_value(data, 'key_findings', 'N/A')[:200]}"
            )
            # Add review-specific fields if present
            rt = data.get('review_type')
            if rt:
                summary += f", review_type={rt}"
            gaps = data.get('explicit_gaps')
            if gaps:
                summary += f", explicit_gaps={str(gaps)[:200]}"
            uncited_summaries.append(summary)

        prompt = (
            f"You are reviewing papers omitted from a synthesis. "
            f"Be concise. One paragraph per paper maximum.\n\n"
            f"The following {len(uncited_pmids)} papers were included in the extraction set "
            f'for "{research_question}" but were NOT cited in the synthesis.\n\n'
            f"For each paper, provide ONE of:\n"
            f"a) What it contributes that should be integrated (cite as [PMID:XXXXXXXX])\n"
            f"b) Why it adds nothing beyond what is already covered (still cite the PMID)\n\n"
            f"Papers:\n" + "\n".join(uncited_summaries)
        )

        try:
            response = llm_client.chat(prompt, temperature=0.2, max_tokens=2000)
            return synthesis_text, response
        except Exception as e:
            return synthesis_text, f"*Forced completion failed: {str(e)[:100]}*"

    def generate_llm_synthesis(
        self,
        research_question: str,
        provider: str = 'deepseek',
        max_tokens: int = 4000
    ) -> str:
        """
        Call LLM to generate narrative synthesis from structured extractions.

        Args:
            research_question: The research question guiding the review
            provider: LLM provider ('deepseek', 'anthropic', 'openai', 'kimi')
            max_tokens: Max output tokens for synthesis

        Returns:
            Markdown string with narrative synthesis
        """
        try:
            # Prepare the structured input
            synthesis_input = self.prepare_synthesis_input()

            # Build prompt
            prompt = SYNTHESIS_PROMPT_TEMPLATE.format(
                n_papers=len(self.extractions),
                research_question=research_question or f"Systematic review of {self.corpus_name} in Parkinson's Disease",
                synthesis_input=synthesis_input
            )

            # Call LLM
            llm = LLMClient(provider=provider)
            response = llm.chat(prompt, temperature=0.3, max_tokens=max_tokens)

            # Validate the response
            validated_text, warnings = self._validate_synthesis(response)
            self.synthesis_warnings.extend(warnings)

            # Enforce citation coverage
            validated_text, uncited_section = self.enforce_citation_coverage(
                validated_text, llm, research_question
            )
            self._uncited_section = uncited_section

            return validated_text

        except Exception as e:
            # Fall back to template-based output
            return (
                "## Synthesis\n\n"
                f"*LLM synthesis failed ({type(e).__name__}: {str(e)[:100]}). "
                "Showing template-based findings instead.*\n\n"
                + self.generate_findings_by_direction()
            )

    # =========================================================================
    # Section Generators
    # =========================================================================

    def generate_executive_summary(self, research_question: str = "") -> str:
        """Generate executive summary section."""
        s = self.stats
        years_range = f"{min(s['years'])}-{max(s['years'])}" if s['years'] else "N/A"

        lines = [
            "## Executive Summary",
            "",
            f"This systematic review analyzed **{s['total_papers']} papers** ({years_range}).",
            "",
        ]

        if research_question:
            lines.extend([f"**Research Question**: {research_question}", ""])

        lines.extend([
            "### Key Statistics",
            "",
            "| Category | Count |",
            "|----------|-------|",
            f"| Total papers analyzed | {s['total_papers']} |",
        ])

        # Add evidence tier counts
        for tier in [1, 2, 3, 4]:
            tier_name = EVIDENCE_TIERS[tier]['name']
            count = s['by_tier'].get(tier, 0)
            lines.append(f"| Tier {tier}: {tier_name} | {count} |")

        lines.append("")
        lines.append("### Finding Directions")
        lines.append("")
        lines.append("| Direction | Count |")
        lines.append("|-----------|-------|")

        # Add finding direction counts
        for direction, count in sorted(s['by_finding'].items(), key=lambda x: -x[1]):
            icon = FINDING_ICONS.get(direction, '❓')
            lines.append(f"| {icon} {direction.replace('_', ' ').title()} | {count} |")

        # Citation stats if available
        if self._citation_stats:
            total = self._citation_stats.get('total', 0)
            cited = self._citation_stats.get('cited', 0)
            uncited = self._citation_stats.get('uncited', 0)
            pct = cited / total * 100 if total else 0
            lines.extend([
                "",
                "### Citation Coverage",
                "",
                "| Metric | Value |",
                "|--------|-------|",
                f"| Papers in corpus | {total} |",
                f"| Papers cited in synthesis | {cited} |",
                f"| Papers in forced completion | {uncited} |",
                f"| Citation coverage | {pct:.0f}% |",
            ])

        return "\n".join(lines)

    def generate_evidence_table(self) -> str:
        """Generate evidence table with all extractions."""
        lines = [
            "## Evidence Table",
            "",
            "| PMID | Year | Study Type | Relevance | Finding | Key Result | Mechanism |",
            "|------|------|------------|-----------|---------|------------|-----------|",
        ]

        for ext in self.extractions:
            data = self._get_extraction_data(ext)

            pmid = ext.get('pmid', '')
            year = ext.get('year', '')
            study_type = _get_field_value(data, 'study_methodology', '')
            relevance = _get_field_value(data, 'relevance', '')

            direction = _get_field_value(data, 'finding_direction', 'not_applicable')
            icon = FINDING_ICONS.get(direction, '❓')

            # Key findings with fallback
            finding = _get_field_value(data, 'key_findings', '') or data.get('key_finding_summary') or ''
            if len(finding) > 80:
                finding = finding[:77] + "..."

            mechanism = data.get('mechanism_of_action') or ''
            if len(mechanism) > 60:
                mechanism = mechanism[:57] + "..."

            lines.append(
                f"| [{pmid}](https://pubmed.ncbi.nlm.nih.gov/{pmid}/) | "
                f"{year} | {study_type} | {relevance} | {icon} | {finding} | {mechanism} |"
            )

        return "\n".join(lines)

    def generate_findings_by_direction(self) -> str:
        """Generate findings grouped by finding type."""
        grouped = {}
        for ext in self.extractions:
            data = self._get_extraction_data(ext)
            direction = _get_field_value(data, 'finding_type', 'unknown')
            grouped.setdefault(direction, []).append((ext, data))

        lines = ["## Findings by Direction", ""]

        for direction in ['positive_association', 'negative_association', 'null_result',
                          'mechanistic_characterization', 'mixed', 'not_applicable']:
            papers = grouped.get(direction, [])
            if not papers:
                continue

            icon = FINDING_ICONS.get(direction, '❓')
            lines.extend([
                f"### {icon} {direction.replace('_', ' ').title()} ({len(papers)} papers)",
                ""
            ])

            for ext, data in papers:  # Show all papers (removed 10-paper cap)
                pmid = ext.get('pmid', '')
                year = ext.get('year', '')
                # Key findings with fallback
                summary = _get_field_value(data, 'key_findings', None) or data.get('key_finding_summary') or 'No summary available'
                lines.append(f"- **PMID {pmid} ({year})**: {summary}")

            lines.append("")

        return "\n".join(lines)

    def generate_study_types_summary(self) -> str:
        """Generate study types summary."""
        lines = ["## Study Types Summary", ""]

        for study_type, count in sorted(self.stats['by_study_type'].items(), key=lambda x: -x[1]):
            pct = 100 * count // max(1, self.stats['total_papers'])
            lines.append(f"- **{study_type.replace('_', ' ').title()}**: {count} papers ({pct}%)")

        return "\n".join(lines)

    def generate_limitations(self) -> str:
        """Generate limitations section."""
        lines = [
            "## Limitations",
            "",
            "### Extraction Limitations",
            ""
        ]

        # Count confidence levels
        high = self.stats['by_confidence'].get('high', 0)
        medium = self.stats['by_confidence'].get('medium', 0)
        low = self.stats['by_confidence'].get('low', 0)

        lines.extend([
            f"- High confidence extractions: {high}",
            f"- Medium confidence extractions: {medium}",
            f"- Low confidence extractions: {low}",
            "",
            "### Methodological Considerations",
            "",
            "1. Extraction is based on available text (abstracts for some papers, full text for others)",
            "2. AI extraction may miss nuances or misclassify edge cases",
            "3. Negative results are often underreported in literature",
        ])

        # Add synthesis warnings if any
        if self.synthesis_warnings:
            lines.extend([
                "",
                "### Synthesis Validation Warnings",
                ""
            ])
            for warning in self.synthesis_warnings:
                lines.append(f"- {warning}")

        return "\n".join(lines)

    def generate_bibliography(self) -> str:
        """Generate bibliography section with numbered entries."""
        lines = [
            "## Bibliography",
            "",
        ]

        for i, ext in enumerate(self.extractions, 1):
            pmid = ext.get('pmid', '')
            year = ext.get('year', '')
            title = ext.get('title', 'Unknown title')
            journal = ext.get('journal', '')

            journal_part = f" *{journal}*." if journal else ""
            lines.append(
                f"[{i}] {title} ({year}).{journal_part} "
                f"[PMID:{pmid}](https://pubmed.ncbi.nlm.nih.gov/{pmid}/)"
            )

        return "\n".join(lines)

    def generate_detailed_extractions_annex(self) -> str:
        """Generate annex with per-paper detailed extraction data."""
        lines = [
            "## Annex: Detailed Extractions",
            "",
            "Per-paper extraction data for cross-reference.",
            "",
        ]

        for i, ext in enumerate(self.extractions, 1):
            pmid = ext.get('pmid', '')
            title = ext.get('title', 'Unknown title')
            year = ext.get('year', '')
            data = self._get_extraction_data(ext)

            lines.append(f"### [{i}] PMID:{pmid} ({year})")
            lines.append(f"**{title}**")
            lines.append("")

            for field_name, value in data.items():
                if value is None or value == '' or value == 'null':
                    continue
                display_name = field_name.replace('_', ' ').title()
                if isinstance(value, (list, dict)):
                    lines.append(f"- **{display_name}**: {json.dumps(value, indent=2)}")
                else:
                    lines.append(f"- **{display_name}**: {value}")

            lines.extend(["", "---", ""])

        return "\n".join(lines)

    def generate_methodology(self, llm_synthesis: bool = False) -> str:
        """Generate methodology section."""
        method_lines = [
            "## Methodology",
            "",
            "This review was generated using:",
            f"- **Corpus**: {self.corpus_name} ({self.stats['total_papers']} papers)",
            "- **Extraction**: AI-assisted structured extraction using LLM (individual extraction per paper)",
            "- **Schema**: Standardized extraction capturing study type, findings, mechanism, relevance, limitations",
        ]

        if llm_synthesis:
            method_lines.append("- **Synthesis**: LLM-generated narrative synthesis from structured extraction data")
        else:
            method_lines.append("- **Synthesis**: Automated aggregation with template-driven generation")

        method_lines.extend([
            "",
            "### Evidence Tiers",
            "",
            "Papers are classified into evidence tiers:",
            "- **Tier 1**: Human clinical trials",
            "- **Tier 2**: Animal model studies (in vivo)",
            "- **Tier 3**: Cell culture, in vitro, and computational studies",
            "- **Tier 4**: Reviews, meta-analyses, and other study types",
            "",
            "---",
            "",
            f"*Generated by SciAI Systematic Review Pipeline on {datetime.now().strftime('%Y-%m-%d %H:%M')}*"
        ])

        return "\n".join(method_lines)

    # =========================================================================
    # Citation Coverage Section
    # =========================================================================

    def generate_uncited_papers_section(self) -> str:
        """Generate 'Papers Not Integrated' section from forced completion.
        Returns empty string if all papers were cited (section omitted).
        """
        if not self._uncited_section:
            return ""

        n = self._citation_stats.get('uncited', 0)
        lines = [
            "## Papers Not Integrated in Main Synthesis",
            "",
            f"The following {n} papers from the extraction set were not cited in "
            "the main synthesis sections above. For each, the reason for non-integration "
            "or marginal contribution is noted.",
            "",
            self._uncited_section,
        ]
        return "\n".join(lines)

    # =========================================================================
    # Corpus Type Detection
    # =========================================================================

    def detect_corpus_type(self) -> str:
        """Detect whether corpus contains review or primary research extractions.
        Checks schema_snapshot of first extraction for template fields.
        Returns 'review' or 'primary'.
        """
        if self._corpus_type:
            return self._corpus_type

        snapshot = self.fetch_schema_snapshot()
        if snapshot:
            common_fields = snapshot.get('common_fields', [])
            field_names = {f.get('name', '') for f in common_fields if isinstance(f, dict)}
            if 'review_type' in field_names:
                self._corpus_type = 'review'
                return 'review'
            if 'study_methodology' in field_names or 'methodology_types' in field_names:
                self._corpus_type = 'primary'
                return 'primary'

        self._corpus_type = 'primary'
        return 'primary'

    def _is_new_primary_template(self) -> bool:
        """Check if this primary corpus uses the new methodology_types template."""
        snapshot = self.fetch_schema_snapshot()
        if snapshot:
            common_fields = snapshot.get('common_fields', [])
            field_names = {f.get('name', '') for f in common_fields if isinstance(f, dict)}
            return 'methodology_types' in field_names
        return False

    # =========================================================================
    # Review-Specific Sections
    # =========================================================================

    def compute_review_statistics(self) -> Dict[str, Any]:
        """Compute review-corpus-specific statistics (mechanical, no LLM)."""
        rstats = {
            'n_papers': len(self.extractions),
            'review_type_counts': Counter(),
            'total_papers_covered': 0,
            'papers_per_review': [],
            'systematic_count': 0,
            'gap_list': [],  # ungrouped for v1
            'temporal_bins': Counter(),
            'literature_end_years': [],
        }

        for ext in self.extractions:
            data = self._get_extraction_data(ext)

            rt = data.get('review_type', 'unknown')
            rstats['review_type_counts'][rt] += 1

            n = data.get('n_papers_reviewed')
            if n:
                try:
                    n_int = int(n)
                    rstats['total_papers_covered'] += n_int
                    rstats['papers_per_review'].append(n_int)
                except (ValueError, TypeError):
                    pass

            if rt in ('systematic_review', 'meta_analysis', 'umbrella_review'):
                rstats['systematic_count'] += 1

            gaps = data.get('explicit_gaps', '')
            if gaps and str(gaps).strip():
                rstats['gap_list'].append({
                    'pmid': ext.get('pmid'),
                    'year': ext.get('year'),
                    'text': str(gaps)[:500],
                })

            year = ext.get('year')
            if year:
                band = f"{(year // 5) * 5}-{(year // 5) * 5 + 4}"
                rstats['temporal_bins'][band] += 1

            end_year = data.get('literature_period_end')
            if end_year:
                try:
                    rstats['literature_end_years'].append(int(end_year))
                except (ValueError, TypeError):
                    pass

        return rstats

    def generate_review_executive_summary(self, research_question: str = "") -> str:
        """Generate executive summary for a review corpus (no evidence tiers)."""
        rstats = self.compute_review_statistics()
        years_range = f"{min(self.stats['years'])}-{max(self.stats['years'])}" if self.stats.get('years') else "N/A"

        lines = [
            "## Executive Summary",
            "",
            f"This review synthesis analyzed **{rstats['n_papers']} review papers** ({years_range}).",
            "",
        ]

        if research_question:
            lines.extend([f"**Research Question**: {research_question}", ""])

        # Review methodology distribution
        lines.extend([
            "### Review Methodology Distribution",
            "",
            "| Review Type | Count | % |",
            "|-------------|-------|---|",
        ])
        for rt, count in rstats['review_type_counts'].most_common():
            pct = count / rstats['n_papers'] * 100 if rstats['n_papers'] else 0
            lines.append(f"| {rt.replace('_', ' ').title()} | {count} | {pct:.0f}% |")

        # Coverage breadth
        med = median(rstats['papers_per_review']) if rstats['papers_per_review'] else 'N/A'
        lines.extend([
            "",
            "### Coverage Breadth",
            "",
            "| Metric | Value |",
            "|--------|-------|",
            f"| Total papers covered by reviews | {rstats['total_papers_covered'] or 'N/A'} |",
            f"| Median papers per review | {med} |",
            f"| Reviews with systematic methodology | {rstats['systematic_count']} |",
        ])

        # Temporal coverage
        if rstats['temporal_bins']:
            lines.extend([
                "",
                "### Temporal Coverage",
                "",
                "| Publication Period | Reviews |",
                "|-------------------|---------|",
            ])
            for band in sorted(rstats['temporal_bins']):
                lines.append(f"| {band} | {rstats['temporal_bins'][band]} |")

        # Gap frequency (ungrouped for v1)
        if rstats['gap_list']:
            lines.extend([
                "",
                "### Identified Gaps",
                "",
                f"{len(rstats['gap_list'])} reviews reported explicit research gaps.",
                "",
            ])

        # Citation stats if available
        if self._citation_stats:
            total = self._citation_stats.get('total', 0)
            cited = self._citation_stats.get('cited', 0)
            uncited = self._citation_stats.get('uncited', 0)
            pct = cited / total * 100 if total else 0
            lines.extend([
                "",
                "### Citation Coverage",
                "",
                "| Metric | Value |",
                "|--------|-------|",
                f"| Papers in corpus | {total} |",
                f"| Papers cited in synthesis | {cited} |",
                f"| Papers in forced completion | {uncited} |",
                f"| Citation coverage | {pct:.0f}% |",
            ])

        return "\n".join(lines)

    def prepare_review_synthesis_input(self) -> str:
        """Prepare structured review extraction data for LLM synthesis."""
        lines = []

        for ext in self.extractions:
            data = self._get_extraction_data(ext)
            pmid = ext.get('pmid', '')
            year = ext.get('year', '')
            review_type = data.get('review_type', 'unknown')
            relevance = _get_field_value(data, 'relevance', 'unknown')
            key_findings = _get_field_value(data, 'key_findings', 'No summary')

            lines.append(f"PMID:{pmid} ({year}) [Type: {review_type}] [Relevance: {relevance}]")
            lines.append(f"  Key findings: {key_findings}")

            # Review-specific fields
            for field_name, label in [
                ('explicit_gaps', 'Explicit gaps'),
                ('consensus_claims', 'Consensus'),
                ('contested_areas', 'Contested areas'),
                ('key_contradictions', 'Contradictions'),
                ('future_directions', 'Future directions'),
                ('genes_covered', 'Genes covered'),
                ('mechanisms_covered', 'Mechanisms covered'),
            ]:
                val = data.get(field_name)
                if val and str(val).strip():
                    lines.append(f"  {label}: {str(val)[:400]}")

            period_start = data.get('literature_period_start')
            period_end = data.get('literature_period_end')
            if period_start or period_end:
                lines.append(f"  Literature period: {period_start or '?'}-{period_end or '?'}")

            n_reviewed = data.get('n_papers_reviewed')
            if n_reviewed:
                lines.append(f"  Papers reviewed: {n_reviewed}")

            databases = data.get('databases_searched')
            if databases:
                lines.append(f"  Databases searched: {databases}")

            confidence = ext.get('extraction_confidence') or 'unknown'
            lines.append(f"  Confidence: {confidence}")
            lines.append("")

        return "\n".join(lines)

    def generate_review_llm_synthesis(
        self,
        research_question: str,
        provider: str = 'deepseek',
        max_tokens: int = 4000
    ) -> str:
        """Call LLM with review-specific prompt."""
        try:
            synthesis_input = self.prepare_review_synthesis_input()
            rq = research_question or f"Review synthesis of {self.corpus_name} in Parkinson's Disease"

            prompt = REVIEW_SYNTHESIS_PROMPT_TEMPLATE.format(
                n_papers=len(self.extractions),
                research_question=rq,
                synthesis_input=synthesis_input,
            )

            llm = LLMClient(provider=provider)
            response = llm.chat(prompt, temperature=0.3, max_tokens=max_tokens)

            validated_text, warnings = self._validate_synthesis(response)
            self.synthesis_warnings.extend(warnings)

            # Enforce citation coverage
            validated_text, uncited_section = self.enforce_citation_coverage(
                validated_text, llm, rq
            )
            self._uncited_section = uncited_section

            return validated_text

        except Exception as e:
            return (
                "## Synthesis\n\n"
                f"*LLM synthesis failed ({type(e).__name__}: {str(e)[:100]}). "
                "Review synthesis unavailable.*\n"
            )

    def generate_review_evidence_table(self) -> str:
        """Generate evidence table for review corpora (no tiers, review-appropriate columns)."""
        lines = [
            "## Review Evidence Table",
            "",
            "| PMID | Year | Review Type | Relevance | Key Findings | Gaps Identified |",
            "|------|------|-------------|-----------|--------------|-----------------|",
        ]

        for ext in self.extractions:
            data = self._get_extraction_data(ext)
            pmid = ext.get('pmid', '')
            year = ext.get('year', '')
            rt = data.get('review_type', '')
            relevance = _get_field_value(data, 'relevance', '')
            findings = _get_field_value(data, 'key_findings', '')
            if len(findings) > 80:
                findings = findings[:77] + "..."
            gaps = str(data.get('explicit_gaps', '') or '')
            if len(gaps) > 60:
                gaps = gaps[:57] + "..."

            lines.append(
                f"| [{pmid}](https://pubmed.ncbi.nlm.nih.gov/{pmid}/) | "
                f"{year} | {rt.replace('_', ' ')} | {relevance} | {findings} | {gaps} |"
            )

        return "\n".join(lines)

    def fetch_schema_snapshot(self) -> Optional[Dict[str, Any]]:
        """
        Fetch the schema snapshot from the corpus extractions.

        The schema_snapshot is stored per extraction and contains:
        - common_fields: List of standard extraction fields
        - specific_fields: List of corpus-specific fields
        - prompt_template: The prompt used for extraction

        Returns:
            Schema snapshot dict or None if not available
        """
        with db_connect() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT schema_snapshot
                    FROM reviews.extractions
                    WHERE corpus_id = %s
                      AND schema_snapshot IS NOT NULL
                    LIMIT 1
                """, (self.corpus_id,))
                row = cur.fetchone()

        if row and row[0]:
            snapshot = row[0]
            if isinstance(snapshot, str):
                try:
                    return json.loads(snapshot)
                except:
                    return None
            return snapshot
        return None

    def generate_schema_annex(self, research_question: str = "") -> str:
        """
        Generate schema documentation annex for the report.

        Documents all extraction fields (common and specific) in a
        consistent format for traceability and reproducibility.

        Args:
            research_question: Research question for context

        Returns:
            Markdown string with schema documentation
        """
        schema_snapshot = self.fetch_schema_snapshot()

        if not schema_snapshot:
            # No schema_snapshot available - likely legacy extraction
            return (
                "## Annex: Extraction Schema\n\n"
                "*Schema documentation not available for this extraction. "
                "This extraction may have been performed before schema snapshots were implemented.*"
            )

        common_fields = schema_snapshot.get('common_fields', [])
        specific_fields = schema_snapshot.get('specific_fields', [])

        # Use the generate_schema_documentation function from schema_editor
        documentation = generate_schema_documentation(
            common_fields=common_fields,
            specific_fields=specific_fields,
            research_question=research_question
        )

        # Wrap as Annex section
        lines = [
            "## Annex: Extraction Schema",
            "",
            "This annex documents the extraction schema used to structure data extraction from each paper.",
            ""
        ]

        # Add the schema documentation (skip its own header since we have one)
        doc_lines = documentation.split('\n')
        # Skip the "## Extraction Schema" header line
        for line in doc_lines:
            if line.strip() == "## Extraction Schema":
                continue
            lines.append(line)

        return '\n'.join(lines)

    # =========================================================================
    # Primary Research (New Methodology-Based Template) Sections
    # =========================================================================

    def compute_primary_statistics(self) -> Dict[str, Any]:
        """Compute primary-research-specific statistics (methodology-based, multi-label)."""
        pstats = {
            'n_papers': len(self.extractions),
            'methodology_type_counts': Counter(),
            'relevance_counts': Counter(),
            'observational_design_counts': Counter(),
            'study_design_clinical_counts': Counter(),
            'species_counts': Counter(),
        }

        for ext in self.extractions:
            data = self._get_extraction_data(ext)

            # Methodology types (multi-label)
            mtypes = data.get('methodology_types', [])
            if isinstance(mtypes, str):
                mtypes = [mtypes]
            if isinstance(mtypes, list):
                for mt in mtypes:
                    pstats['methodology_type_counts'][mt] += 1

            # Relevance
            rel = _get_field_value(data, 'relevance', 'unknown')
            pstats['relevance_counts'][rel] += 1

            # Observational design (multi-label)
            obs_design = data.get('observational_design', [])
            if isinstance(obs_design, str):
                obs_design = [obs_design]
            if isinstance(obs_design, list):
                for od in obs_design:
                    if od:
                        pstats['observational_design_counts'][od] += 1

            # Clinical study design
            clinical_design = data.get('study_design_clinical')
            if clinical_design:
                pstats['study_design_clinical_counts'][clinical_design] += 1

            # Species (for animal studies)
            species = data.get('species')
            if species:
                pstats['species_counts'][species] += 1

        return pstats

    def prepare_primary_synthesis_input(self) -> str:
        """Prepare structured primary research data organized by methodology type."""
        by_type = {t: [] for t in ['clinical', 'observational', 'animal', 'laboratory', 'computational']}
        uncategorized = []

        for ext in self.extractions:
            data = self._get_extraction_data(ext)
            mtypes = data.get('methodology_types', [])
            if isinstance(mtypes, str):
                mtypes = [mtypes]
            if not mtypes:
                uncategorized.append((ext, data))
            else:
                for mt in mtypes:
                    if mt in by_type:
                        by_type[mt].append((ext, data))
                    else:
                        uncategorized.append((ext, data))

        lines = []
        type_order = ['observational', 'laboratory', 'animal', 'computational', 'clinical']
        for mtype in type_order:
            papers = by_type[mtype]
            if not papers:
                continue
            lines.append(f"\n=== {mtype.upper()} STUDIES ({len(papers)} papers) ===\n")
            for ext, data in papers:
                pmid = ext.get('pmid', '')
                year = ext.get('year', '')
                relevance = _get_field_value(data, 'relevance', 'unknown')
                study_design = data.get('study_design', 'Not specified')
                findings = _get_field_value(data, 'main_findings', 'No summary')
                limitations = _get_field_value(data, 'limitations', 'Not specified')

                lines.append(f"PMID:{pmid} ({year}) [Relevance: {relevance}]")
                lines.append(f"  Study design: {study_design}")
                lines.append(f"  Main findings: {findings}")

                # Type-specific key fields
                if mtype == 'observational':
                    obs_d = data.get('observational_design', [])
                    if obs_d:
                        lines.append(f"  Observational design: {obs_d}")
                    gene = data.get('gene_variant', [])
                    if gene:
                        lines.append(f"  Gene/variant: {gene}")
                    ancestry = data.get('genetic_ancestry')
                    if ancestry:
                        lines.append(f"  Ancestry: {ancestry}")
                    repl = data.get('replication_status')
                    if repl:
                        lines.append(f"  Replication: {repl}")
                    ss = data.get('sample_size')
                    if ss:
                        lines.append(f"  Sample size: {ss}")
                elif mtype == 'laboratory':
                    pathway = data.get('pathway')
                    if pathway:
                        lines.append(f"  Pathway: {pathway}")
                    process = data.get('pathological_process', [])
                    if process:
                        lines.append(f"  Process: {process}")
                    moa = data.get('mechanism_of_action')
                    if moa:
                        lines.append(f"  Mechanism: {moa}")
                    proteins = data.get('proteins_involved', [])
                    if proteins:
                        lines.append(f"  Proteins: {proteins}")
                elif mtype == 'animal':
                    species = data.get('species')
                    if species:
                        lines.append(f"  Species: {species}")
                    model = data.get('animal_model')
                    if model:
                        lines.append(f"  Model: {model}")
                elif mtype == 'computational':
                    comp_model = data.get('computational_model')
                    if comp_model:
                        lines.append(f"  Method: {comp_model}")
                elif mtype == 'clinical':
                    compound = data.get('compound')
                    if compound:
                        lines.append(f"  Compound: {compound}")
                    ss = data.get('sample_size')
                    if ss:
                        lines.append(f"  Sample size: {ss}")
                    outcome = data.get('outcome_measures')
                    if outcome:
                        lines.append(f"  Outcomes: {outcome}")

                lines.append(f"  Limitations: {limitations}")
                lines.append("")

        if uncategorized:
            lines.append(f"\n=== UNCATEGORIZED ({len(uncategorized)} papers) ===\n")
            for ext, data in uncategorized:
                pmid = ext.get('pmid', '')
                year = ext.get('year', '')
                findings = _get_field_value(data, 'main_findings', 'No summary')
                lines.append(f"PMID:{pmid} ({year}): {findings}")
                lines.append("")

        # Corpus statistics
        lines.append("\n=== CORPUS STATISTICS ===")
        lines.append(f"- Total papers: {len(self.extractions)}")
        pstats = self.compute_primary_statistics()
        type_str = ", ".join(
            f"{mt.title()}: {c}" for mt, c in pstats['methodology_type_counts'].most_common()
        )
        lines.append(f"- By methodology type: {type_str}")
        rel_str = ", ".join(
            f"{r}: {c}" for r, c in sorted(pstats['relevance_counts'].items(), key=lambda x: -x[1])
        )
        lines.append(f"- By relevance: {rel_str}")
        if self.stats.get('years'):
            lines.append(f"- Year range: {min(self.stats['years'])}-{max(self.stats['years'])}")

        return "\n".join(lines)

    def generate_primary_executive_summary(self, research_question: str = "") -> str:
        """Generate executive summary for primary research corpus (methodology-based)."""
        pstats = self.compute_primary_statistics()
        years_range = f"{min(self.stats['years'])}-{max(self.stats['years'])}" if self.stats.get('years') else "N/A"

        lines = [
            "## Executive Summary",
            "",
            f"This systematic review analyzed **{pstats['n_papers']} primary research papers** ({years_range}).",
            "",
        ]
        if research_question:
            lines.extend([f"**Research Question**: {research_question}", ""])

        # Methodology Distribution table
        lines.extend([
            "### Methodology Distribution",
            "",
            "| Methodology | Papers | % of Corpus |",
            "|-------------|--------|-------------|",
        ])
        for mtype in ['clinical', 'observational', 'animal', 'laboratory', 'computational']:
            count = pstats['methodology_type_counts'].get(mtype, 0)
            pct = count / pstats['n_papers'] * 100 if pstats['n_papers'] else 0
            lines.append(f"| {mtype.title()} | {count} | {pct:.0f}% |")
        lines.extend(["", "*Papers may use multiple methodologies; percentages may sum to >100%.*"])

        # Top Study Designs
        top_designs = (
            pstats['observational_design_counts']
            + pstats['study_design_clinical_counts']
            + pstats['species_counts']
        )
        if top_designs:
            lines.extend([
                "",
                "### Top Study Designs",
                "",
                "| Study Design | Count |",
                "|--------------|-------|",
            ])
            for design, count in top_designs.most_common(10):
                lines.append(f"| {design.replace('_', ' ').title()} | {count} |")

        # Corpus Composition
        lines.extend([
            "",
            "### Corpus Composition",
            "",
            "| Metric | Value |",
            "|--------|-------|",
        ])
        for rel_val in ['high', 'medium', 'low', 'not_relevant']:
            count = pstats['relevance_counts'].get(rel_val, 0)
            if count > 0:
                lines.append(f"| Relevance: {rel_val} | {count} |")
        if self.stats.get('years'):
            lines.append(f"| Date range | {min(self.stats['years'])} - {max(self.stats['years'])} |")

        # Citation stats (reuse from existing)
        if self._citation_stats:
            total = self._citation_stats.get('total', 0)
            cited = self._citation_stats.get('cited', 0)
            uncited = self._citation_stats.get('uncited', 0)
            pct = cited / total * 100 if total else 0
            lines.extend([
                "",
                "### Citation Coverage",
                "",
                "| Metric | Value |",
                "|--------|-------|",
                f"| Papers in corpus | {total} |",
                f"| Papers cited in synthesis | {cited} |",
                f"| Papers in forced completion | {uncited} |",
                f"| Citation coverage | {pct:.0f}% |",
            ])

        return "\n".join(lines)

    def generate_primary_llm_synthesis(
        self,
        research_question: str,
        provider: str = 'deepseek',
        max_tokens: int = 4000
    ) -> str:
        """Call LLM with primary-research-specific methodology-organized prompt."""
        try:
            synthesis_input = self.prepare_primary_synthesis_input()
            pstats = self.compute_primary_statistics()

            type_counts_parts = []
            for mtype in ['observational', 'laboratory', 'animal', 'computational', 'clinical']:
                count = pstats['methodology_type_counts'].get(mtype, 0)
                if count > 0:
                    type_counts_parts.append(f"{mtype.title()}: {count}")
            methodology_type_counts = ", ".join(type_counts_parts)

            rq = research_question or f"Systematic review of {self.corpus_name} in Parkinson's Disease"

            prompt = PRIMARY_SYNTHESIS_PROMPT_TEMPLATE.format(
                n_papers=len(self.extractions),
                research_question=rq,
                methodology_type_counts=methodology_type_counts,
                synthesis_input=synthesis_input,
            )

            llm = LLMClient(provider=provider)
            response = llm.chat(prompt, temperature=0.3, max_tokens=max_tokens)

            validated_text, warnings = self._validate_synthesis(response)
            self.synthesis_warnings.extend(warnings)

            validated_text, uncited_section = self.enforce_citation_coverage(
                validated_text, llm, rq
            )
            self._uncited_section = uncited_section

            return validated_text

        except Exception as e:
            return (
                "## Synthesis\n\n"
                f"*LLM synthesis failed ({type(e).__name__}: {str(e)[:100]}). "
                "Primary research synthesis unavailable.*\n"
            )

    def generate_primary_evidence_table(self) -> str:
        """Generate evidence table for primary research (methodology-based columns)."""
        lines = [
            "## Evidence Table",
            "",
            "| PMID | Year | Methodology Types | Study Design | Relevance | Key Result |",
            "|------|------|-------------------|--------------|-----------|------------|",
        ]

        for ext in self.extractions:
            data = self._get_extraction_data(ext)
            pmid = ext.get('pmid', '')
            year = ext.get('year', '')

            mtypes = data.get('methodology_types', [])
            if isinstance(mtypes, list):
                mtypes_str = ', '.join(mtypes)
            else:
                mtypes_str = str(mtypes) if mtypes else ''

            study_design = data.get('study_design', '')
            if len(study_design) > 40:
                study_design = study_design[:37] + "..."

            relevance = _get_field_value(data, 'relevance', '')

            finding = _get_field_value(data, 'main_findings', '')
            if len(finding) > 80:
                finding = finding[:77] + "..."

            lines.append(
                f"| [{pmid}](https://pubmed.ncbi.nlm.nih.gov/{pmid}/) | "
                f"{year} | {mtypes_str} | {study_design} | {relevance} | {finding} |"
            )

        return "\n".join(lines)

    # =========================================================================
    # Main Report Generation
    # =========================================================================

    def generate_report(
        self,
        research_question: str = "",
        sections: Optional[List[str]] = None,
        llm_synthesis: bool = False,
        llm_provider: str = 'deepseek',
        llm_max_tokens: int = 4000
    ) -> str:
        """Generate complete systematic review report."""

        # Fetch data if not already done
        if not self.extractions:
            self.fetch_extractions()

        if not self.extractions:
            return f"# No extractions found for corpus: {self.corpus_name}\n\nRun extraction pipeline first."

        self.calculate_statistics()

        # Detect corpus type (review vs primary research)
        corpus_type = self.detect_corpus_type()
        is_review = corpus_type == 'review'
        is_new_primary = (not is_review) and self._is_new_primary_template()

        # Default sections based on corpus type and llm_synthesis flag
        if sections is None:
            if is_review:
                if llm_synthesis:
                    sections = ['executive_summary', 'llm_synthesis', 'evidence_table',
                               'limitations', 'bibliography',
                               'detailed_extractions', 'schema_annex']
                else:
                    sections = ['executive_summary', 'evidence_table',
                               'limitations', 'bibliography',
                               'detailed_extractions', 'schema_annex']
            elif is_new_primary:
                if llm_synthesis:
                    sections = ['executive_summary', 'llm_synthesis', 'evidence_table',
                               'study_types', 'limitations', 'bibliography',
                               'detailed_extractions', 'schema_annex', 'methodology']
                else:
                    sections = ['executive_summary', 'evidence_table',
                               'study_types', 'limitations', 'bibliography',
                               'detailed_extractions', 'schema_annex', 'methodology']
            else:
                # Legacy primary template
                if llm_synthesis:
                    sections = ['executive_summary', 'llm_synthesis', 'evidence_table',
                               'study_types', 'limitations', 'bibliography',
                               'detailed_extractions', 'schema_annex', 'methodology']
                else:
                    sections = ['executive_summary', 'findings_by_direction', 'evidence_table',
                               'study_types', 'limitations', 'bibliography',
                               'detailed_extractions', 'schema_annex', 'methodology']

        # Build title
        title = f"Systematic Review: {self.corpus_name}"

        # Generate document
        doc_lines = [
            f"# {title}",
            "",
            f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            f"**Papers Analyzed**: {self.stats['total_papers']}",
        ]
        if is_review:
            doc_lines.append("**Extraction Template**: Review / Meta-Analysis")
        elif is_new_primary:
            doc_lines.append("**Extraction Template**: Primary Research (methodology-based)")
        if llm_synthesis:
            doc_lines.append(f"**LLM**: {llm_provider}")

        if research_question:
            doc_lines.append(f"**Research Question**: {research_question}")

        doc_lines.extend(["", "---", ""])

        # Section generators — branch on corpus type
        if is_review:
            section_generators = {
                'executive_summary': lambda: self.generate_review_executive_summary(research_question),
                'llm_synthesis': lambda: self.generate_review_llm_synthesis(research_question, llm_provider, llm_max_tokens),
                'evidence_table': self.generate_review_evidence_table,
                'limitations': self.generate_limitations,
                'bibliography': self.generate_bibliography,
                'detailed_extractions': self.generate_detailed_extractions_annex,
                'schema_annex': lambda: self.generate_schema_annex(research_question),
            }
        elif is_new_primary:
            section_generators = {
                'executive_summary': lambda: self.generate_primary_executive_summary(research_question),
                'llm_synthesis': lambda: self.generate_primary_llm_synthesis(research_question, llm_provider, llm_max_tokens),
                'evidence_table': self.generate_primary_evidence_table,
                'study_types': self.generate_study_types_summary,
                'limitations': self.generate_limitations,
                'bibliography': self.generate_bibliography,
                'detailed_extractions': self.generate_detailed_extractions_annex,
                'schema_annex': lambda: self.generate_schema_annex(research_question),
                'methodology': lambda: self.generate_methodology(llm_synthesis),
            }
        else:
            # Legacy primary template
            section_generators = {
                'executive_summary': lambda: self.generate_executive_summary(research_question),
                'llm_synthesis': lambda: self.generate_llm_synthesis(research_question, llm_provider, llm_max_tokens),
                'evidence_table': self.generate_evidence_table,
                'findings_by_direction': self.generate_findings_by_direction,
                'study_types': self.generate_study_types_summary,
                'limitations': self.generate_limitations,
                'bibliography': self.generate_bibliography,
                'detailed_extractions': self.generate_detailed_extractions_annex,
                'schema_annex': lambda: self.generate_schema_annex(research_question),
                'methodology': lambda: self.generate_methodology(llm_synthesis),
            }

        for section_name in sections:
            generator = section_generators.get(section_name)
            if generator:
                doc_lines.append(generator())
                doc_lines.extend(["", "---", ""])

        # Append uncited papers section (after all other sections, before end)
        uncited_section = self.generate_uncited_papers_section()
        if uncited_section:
            doc_lines.append(uncited_section)
            doc_lines.extend(["", "---", ""])

        return "\n".join(doc_lines)


def render_synthesis_tab(corpus_id: int, corpus_name: str):
    """Render the synthesis tab UI in Streamlit."""
    import streamlit as st

    st.markdown("### Generate Systematic Review Report")
    st.caption("Create a structured report from your extractions")

    # Check if we have extractions
    generator = SynthesisReportGenerator(corpus_id, corpus_name)
    extractions = generator.fetch_extractions()

    if not extractions:
        st.warning("No extractions found. Run extraction first using the 'Run Extraction' tab.")
        return

    generator.calculate_statistics()
    corpus_type = generator.detect_corpus_type()
    is_review_corpus = corpus_type == 'review'
    is_new_primary = (not is_review_corpus) and generator._is_new_primary_template()

    if is_review_corpus:
        st.info("Review corpus detected — using review-specific synthesis prompt and report template.")
    elif is_new_primary:
        st.info("Primary research corpus detected — using methodology-based synthesis.")

    # Show extraction stats
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Extractions", generator.stats['total_papers'])
    if is_review_corpus:
        rstats = generator.compute_review_statistics()
        with col2:
            st.metric("Systematic Reviews", rstats['systematic_count'])
        with col3:
            st.metric("Total Papers Covered", rstats['total_papers_covered'] or 'N/A')
        with col4:
            st.metric("Gaps Reported", len(rstats['gap_list']))
    elif is_new_primary:
        by_mt = generator.stats.get('by_methodology_type', {})
        with col2:
            # Show dominant methodology type
            if by_mt:
                dominant = max(by_mt, key=by_mt.get)
                st.metric("Dominant Methodology", dominant.title())
            else:
                st.metric("Methodology Types", "N/A")
        with col3:
            high_rel = generator.stats['by_relevance'].get('high', 0)
            st.metric("High Relevance", high_rel)
        with col4:
            st.metric("Methodology Types", len(by_mt))
    else:
        with col2:
            positive = generator.stats['by_finding'].get('positive', 0)
            st.metric("Positive Findings", positive)
        with col3:
            negative = generator.stats['by_finding'].get('negative', 0)
            st.metric("Negative Findings", negative)
        with col4:
            tier1 = generator.stats['by_tier'].get(1, 0)
            st.metric("Human Studies (Tier 1)", tier1)

    st.markdown("---")

    # Report configuration
    st.markdown("#### Report Configuration")

    # Auto-populate from corpus definition
    synth_rq_key = "synthesis_research_question"
    if synth_rq_key not in st.session_state:
        try:
            with db_connect() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT research_question FROM reviews.corpus_definitions WHERE corpus_id = %s", (corpus_id,))
                    row = cur.fetchone()
                    if row and row[0]:
                        st.session_state[synth_rq_key] = row[0]
        except Exception:
            pass

    research_question = st.text_area(
        "Research Question",
        placeholder="e.g., What is the therapeutic potential of X for disease Y?",
        key=synth_rq_key,
        height=80
    )

    # Compound/Drug review options
    is_compound_review = st.checkbox(
        "This review covers a specific drug or compound",
        value=False,
        key="is_compound_review"
    )

    if is_compound_review:
        regulatory_context = st.text_area(
            "Regulatory Context (paste brief summary)",
            placeholder="e.g., EGb 761 is approved as prescription medicine in EU for dementia. "
                        "Not FDA-approved in US; classified as dietary supplement under DSHEA...",
            height=100,
            key="regulatory_context"
        )

        clinical_trials = st.text_area(
            "Clinical Trials Registry Data",
            placeholder="Paste NCT IDs, status, and key details from ClinicalTrials.gov",
            height=100,
            key="clinical_trials_data"
        )

    st.markdown("---")

    # LLM Synthesis option
    st.markdown("#### Synthesis Method")

    use_llm = st.checkbox(
        "Use LLM synthesis (recommended)",
        value=True,
        key="synthesis_use_llm",
        help="Generate a narrative synthesis using an LLM. If unchecked, uses template-based output."
    )

    if use_llm:
        col_provider, col_cost = st.columns([2, 1])
        with col_provider:
            provider = st.selectbox(
                "LLM Provider",
                options=['deepseek', 'anthropic', 'openai', 'kimi'],
                key="synthesis_provider",
                help="DeepSeek is recommended (lowest cost, good quality)"
            )
        with col_cost:
            # Estimate cost (roughly 9000 input tokens + 4000 output)
            if provider == 'deepseek':
                est_cost = 0.002
            elif provider == 'kimi':
                est_cost = 0.015
            elif provider == 'anthropic':
                est_cost = 0.10
            else:
                est_cost = 0.08
            st.metric("Est. Cost", f"${est_cost:.3f}")
    else:
        provider = 'deepseek'

    st.markdown("---")

    # Section selection
    st.markdown("#### Sections to include")

    col_sections = st.columns(3)
    selected_sections = []

    # Sections inappropriate for review corpora
    review_excluded = {'findings_by_direction', 'study_types', 'methodology'}
    # New primary template doesn't use tier-based findings_by_direction
    new_primary_excluded = {'findings_by_direction'}

    shown_idx = 0
    for section_id, section_name, default in DEFAULT_SECTIONS:
        # Skip llm_synthesis if not using LLM, skip findings_by_direction if using LLM
        if section_id == 'llm_synthesis' and not use_llm:
            continue
        if section_id == 'findings_by_direction' and use_llm:
            continue
        # Skip primary-only sections for review corpora
        if is_review_corpus and section_id in review_excluded:
            continue
        # Skip tier-based sections for new primary template
        if is_new_primary and section_id in new_primary_excluded:
            continue

        with col_sections[shown_idx % 3]:
            if st.checkbox(section_name, value=default, key=f"synthesis_section_{section_id}"):
                selected_sections.append(section_id)
        shown_idx += 1

    st.markdown("---")

    # Generate button
    if st.button("Generate Report", type="primary", use_container_width=True):
        if use_llm:
            with st.spinner("Generating narrative synthesis... (this may take 15-30 seconds)"):
                report = generator.generate_report(
                    research_question=research_question,
                    sections=selected_sections,
                    llm_synthesis=True,
                    llm_provider=provider,
                    llm_max_tokens=4000
                )
        else:
            with st.spinner("Generating report..."):
                report = generator.generate_report(
                    research_question=research_question,
                    sections=selected_sections,
                    llm_synthesis=False
                )

        st.session_state['synthesis_report'] = report
        st.session_state['synthesis_corpus_name'] = corpus_name

        # Show warnings if any
        if generator.synthesis_warnings:
            for warning in generator.synthesis_warnings:
                st.warning(warning)

    # Display report if generated
    if 'synthesis_report' in st.session_state:
        st.markdown("---")
        st.markdown("### Generated Report")

        # Download button
        report = st.session_state['synthesis_report']
        corpus_for_file = st.session_state.get('synthesis_corpus_name', 'corpus')
        filename = f"systematic_review_{corpus_for_file.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d')}.md"

        st.download_button(
            "Download Report (Markdown)",
            data=report,
            file_name=filename,
            mime="text/markdown",
            use_container_width=True
        )

        # Display with expander
        with st.expander("Preview Report", expanded=True):
            st.markdown(report)
