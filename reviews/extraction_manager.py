"""
Generalized extraction pipeline (evolved from Anle138b).

Manages schema-based extraction from corpus papers using LLMs.
"""
from __future__ import annotations

import json
import re
import time
import traceback
from datetime import datetime
from typing import Optional, List, Dict, Any, Callable

from psycopg.rows import dict_row

from rag.llm import LLMClient
from store.db import connect as db_connect


# =============================================================================
# Extraction Templates (replace legacy common fields)
# =============================================================================

TEMPLATE_PRIMARY_RESEARCH = [
    {
        'name': 'methodology_types',
        'display_name': 'Methodology Types',
        'type': 'multi_enum',
        'required': True,
        'values': ['clinical', 'observational', 'animal', 'laboratory', 'computational'],
        'description': 'Research methodologies used in this paper. Select ALL that apply.'
    },
    {
        'name': 'study_design',
        'display_name': 'Study Design',
        'type': 'text',
        'required': True,
        'description': "Brief description of the study design (e.g., 'multi-ethnic GWAS meta-analysis', 'case-control association study of 500 PD patients and 500 controls', 'rotenone mouse model with behavioral testing')"
    },
    {
        'name': 'relevance',
        'display_name': 'Relevance',
        'type': 'enum',
        'required': True,
        'values': ['high', 'medium', 'low', 'not_relevant'],
        'description': 'Relevance to the research question'
    },
    {
        'name': 'finding_type',
        'display_name': 'Finding Type',
        'type': 'enum',
        'required': True,
        'values': [
            'positive_association', 'negative_association', 'null_result',
            'mechanistic_characterization', 'mixed', 'not_applicable',
        ],
        'description': (
            'Overall direction of the paper\'s main finding regarding the research question. '
            'Use positive_association for findings supporting a hypothesis or demonstrating an effect. '
            'Use negative_association for findings contradicting a hypothesis. '
            'Use null_result for studies that found no significant association or effect. '
            'Use mechanistic_characterization for studies describing mechanisms without testing a directional hypothesis. '
            'Use mixed for studies with contradictory results across endpoints. '
            'Use not_applicable for methodology papers, tools, or databases.'
        ),
    },
    {
        'name': 'main_findings',
        'display_name': 'Main Findings',
        'type': 'text',
        'required': True,
        'description': '2-3 sentence summary of the paper\'s main findings. Be specific — include key numbers (OR, p-value, sample size, effect size) where available.'
    },
    {
        'name': 'limitations',
        'display_name': 'Limitations',
        'type': 'text',
        'required': False,
        'description': 'Limitations stated by the authors or evident from the design'
    },
]

# =============================================================================
# Type-Specific Field Sets (Primary Research)
# =============================================================================

PRIMARY_CLINICAL_FIELDS = [
    {'name': 'compound', 'type': 'text', 'description': 'Drug/compound tested'},
    {'name': 'compound_class', 'type': 'text', 'description': 'Class of compound (e.g., LRRK2 kinase inhibitor, GCase activator)'},
    {'name': 'therapeutic_action', 'type': 'text', 'description': 'Intended therapeutic mechanism'},
    {'name': 'adverse_effects', 'type': 'text', 'description': 'Reported adverse effects'},
    {'name': 'sample_size', 'type': 'integer', 'description': 'Number of participants'},
    {'name': 'sample_coverage', 'type': 'text', 'description': 'Inclusion/exclusion criteria, recruitment setting'},
    {'name': 'control_group', 'type': 'text', 'description': 'Control group description (placebo, active comparator, none)'},
    {'name': 'study_design_clinical', 'type': 'enum', 'values': ['rct', 'open_label', 'crossover', 'single_arm', 'retrospective', 'other'], 'description': 'Clinical study design'},
    {'name': 'outcome_measures', 'type': 'text', 'description': 'Primary and secondary outcomes measured'},
    {'name': 'effect_size', 'type': 'text', 'description': 'Reported effect size with confidence intervals'},
    {'name': 'statistical_evaluation', 'type': 'text', 'description': 'Statistical methods and significance thresholds'},
    {'name': 'staging', 'type': 'text', 'description': 'Disease stage of participants (e.g., early PD, H&Y 1-2)'},
    {'name': 'ethnic_coverage', 'type': 'text', 'description': 'Ethnic/ancestry composition of study population'},
    {'name': 'gender_coverage', 'type': 'text', 'description': 'Gender distribution of study population'},
]

PRIMARY_OBSERVATIONAL_FIELDS = [
    {'name': 'observational_design', 'type': 'multi_enum', 'values': ['gwas', 'candidate_gene', 'case_control', 'cohort_longitudinal', 'family_linkage', 'genome_sequencing', 'epigenetic', 'biomarker', 'monogenic_characterization', 'other'], 'description': 'Type(s) of observational study design. Select all that apply.'},
    {'name': 'gene_variant', 'type': 'multi_enum', 'values': ['LRRK2', 'GBA', 'SNCA', 'PINK1', 'Parkin', 'VPS35', 'MAPT', 'GCH1', 'CHCHD2', 'other'], 'allow_other': True, 'description': 'Gene(s) or variant(s) studied'},
    {'name': 'genetic_ancestry', 'type': 'text', 'description': 'Ancestry/population of subjects (e.g., European, East Asian, African, Ashkenazi Jewish, admixed)'},
    {'name': 'variant_type', 'type': 'enum', 'values': ['causative_mutation', 'risk_variant', 'protective_variant', 'modifier', 'unknown'], 'description': 'Type of genetic variant'},
    {'name': 'inheritance_pattern', 'type': 'enum', 'values': ['autosomal_dominant', 'autosomal_recessive', 'de_novo', 'complex_multifactorial', 'x_linked', 'not_applicable'], 'description': 'Mode of inheritance'},
    {'name': 'regional_specificity', 'type': 'text', 'description': 'Geographic or population-specific findings'},
    {'name': 'replication_status', 'type': 'enum', 'values': ['replicated_independently', 'not_replicated', 'conflicting_replication', 'not_yet_tested', 'not_applicable'], 'description': 'Whether findings have been replicated'},
    {'name': 'control_group', 'type': 'text', 'description': 'Control group (matched controls, population controls, family members)'},
    {'name': 'sample_size', 'type': 'text', 'description': 'Sample size (cases and controls separately if applicable)'},
    {'name': 'environmental_factor', 'type': 'text', 'description': 'Environmental factors studied in interaction with genetics'},
    {'name': 'behavioral_factor', 'type': 'text', 'description': 'Behavioral factors studied'},
]

PRIMARY_ANIMAL_FIELDS = [
    {'name': 'species', 'type': 'text', 'description': 'Species (mouse, rat, C. elegans, Drosophila, primate, zebrafish)'},
    {'name': 'animal_model', 'type': 'text', 'description': 'Specific model (e.g., MPTP, rotenone, 6-OHDA, transgenic A53T, LRRK2 G2019S knock-in)'},
    {'name': 'dose_regimen', 'type': 'text', 'description': 'Dose, route, duration if applicable'},
    {'name': 'effect_size', 'type': 'text', 'description': 'Reported effect size'},
    {'name': 'statistics', 'type': 'text', 'description': 'Statistical methods and significance'},
]

PRIMARY_LABORATORY_FIELDS = [
    {'name': 'pathway', 'type': 'text', 'description': 'Signaling pathway(s) investigated (e.g., mTOR, NF-kB, PI3K/Akt, Rab GTPase)'},
    {'name': 'pathological_process', 'type': 'multi_enum', 'values': ['oxidative_stress', 'neuroinflammation', 'protein_aggregation', 'apoptosis', 'autophagy', 'excitotoxicity', 'calcium_dysregulation', 'lysosomal_dysfunction', 'mitochondrial_dysfunction', 'other'], 'description': 'Pathological process studied'},
    {'name': 'organelles_involved', 'type': 'text', 'description': 'Specific organelles implicated (mitochondria, lysosome, ER, synapse)'},
    {'name': 'mechanism_of_action', 'type': 'text', 'description': 'How the studied factor operates mechanistically'},
    {'name': 'proteins_involved', 'type': 'multi_enum', 'values': ['alpha_synuclein', 'LRRK2', 'parkin', 'PINK1', 'DJ-1', 'GBA', 'tau', 'TDP-43', 'other'], 'allow_other': True, 'description': 'Key proteins studied'},
    {'name': 'genes_studied', 'type': 'text', 'description': 'Genes studied (beyond those in gene_variant)'},
    {'name': 'gene_editing', 'type': 'text', 'description': 'Gene editing technique used if applicable (CRISPR, siRNA, overexpression)'},
]

PRIMARY_COMPUTATIONAL_FIELDS = [
    {'name': 'computational_model', 'type': 'text', 'description': 'Type of computational model/method (molecular dynamics, network analysis, PRS, machine learning, structural prediction)'},
    {'name': 'pathways_modeled', 'type': 'text', 'description': 'Biological pathways modeled'},
    {'name': 'statistics', 'type': 'text', 'description': 'Statistical methods and validation approaches'},
    {'name': 'substance', 'type': 'text', 'description': 'Substance/molecule modeled if applicable'},
    {'name': 'pathology_modeled', 'type': 'text', 'description': 'Pathological process modeled'},
]

PRIMARY_TYPE_SPECIFIC_FIELDS = {
    'clinical': PRIMARY_CLINICAL_FIELDS,
    'observational': PRIMARY_OBSERVATIONAL_FIELDS,
    'animal': PRIMARY_ANIMAL_FIELDS,
    'laboratory': PRIMARY_LABORATORY_FIELDS,
    'computational': PRIMARY_COMPUTATIONAL_FIELDS,
}

TEMPLATE_REVIEW = [
    {
        'name': 'review_type',
        'display_name': 'Review Type',
        'type': 'enum',
        'required': True,
        'values': ['narrative_review', 'systematic_review', 'meta_analysis', 'scoping_review'],
        'description': 'Type of review article'
    },
    {
        'name': 'literature_period_start',
        'display_name': 'Literature Period Start',
        'type': 'integer',
        'required': False,
        'description': 'Earliest publication year covered in the review'
    },
    {
        'name': 'literature_period_end',
        'display_name': 'Literature Period End',
        'type': 'integer',
        'required': False,
        'description': 'Latest publication year covered in the review'
    },
    {
        'name': 'genes_covered',
        'display_name': 'Genes Covered',
        'type': 'multi_enum',
        'required': False,
        'values': ['LRRK2', 'GBA', 'SNCA', 'PINK1', 'Parkin', 'VPS35', 'MAPT', 'GCH1', 'CHCHD2'],
        'allow_other': True,
        'description': 'Which genes/variants are central to this review'
    },
    {
        'name': 'mechanisms_covered',
        'display_name': 'Mechanisms Covered',
        'type': 'multi_enum',
        'required': False,
        'values': ['oxidative_stress', 'neuroinflammation', 'protein_aggregation',
                   'mitochondrial_dysfunction', 'lysosomal_dysfunction', 'synaptic_dysfunction',
                   'autophagy', 'calcium_dysregulation'],
        'allow_other': True,
        'description': 'Which mechanisms are discussed in the review'
    },
    {
        'name': 'consensus_claims',
        'display_name': 'Consensus Claims',
        'type': 'text',
        'required': False,
        'description': 'What the review presents as established consensus'
    },
    {
        'name': 'contested_areas',
        'display_name': 'Contested Areas',
        'type': 'text',
        'required': False,
        'description': 'Findings or interpretations flagged as conflicting'
    },
    {
        'name': 'explicit_gaps',
        'display_name': 'Explicit Gaps',
        'type': 'text',
        'required': True,
        'description': 'Research gaps the authors themselves identify — MOST IMPORTANT FIELD'
    },
    {
        'name': 'future_directions',
        'display_name': 'Future Directions',
        'type': 'text',
        'required': False,
        'description': 'Research the authors call for'
    },
    {
        'name': 'key_contradictions',
        'display_name': 'Key Contradictions',
        'type': 'text',
        'required': False,
        'description': 'Specific contradictions between studies highlighted in the review'
    },
    {
        'name': 'relevance',
        'display_name': 'Relevance',
        'type': 'enum',
        'required': True,
        'values': ['high', 'medium', 'low', 'not_relevant'],
        'description': 'Relevance to the research question'
    },
    {
        'name': 'key_findings',
        'display_name': 'Key Findings',
        'type': 'text',
        'required': True,
        'description': '2-3 sentence summary of the review\'s main message'
    },
]

TEMPLATES = {
    'primary_research': {'name': 'Primary Research', 'fields': TEMPLATE_PRIMARY_RESEARCH},
    'review': {'name': 'Review / Meta-Analysis / Systematic Review', 'fields': TEMPLATE_REVIEW},
}

# Legacy alias for backward compatibility (used by existing code that imports COMMON_FIELDS)
COMMON_FIELDS = TEMPLATE_PRIMARY_RESEARCH
COMMON_FIELD_NAMES = {f['name'] for t in TEMPLATES.values() for f in t['fields']}


def _format_field_spec(f: Dict[str, Any]) -> str:
    """Format a single field definition for inclusion in an LLM extraction prompt."""
    spec = f"- **{f['name']}** ({f['type']}"
    if f.get('required'):
        spec += ", required"
    spec += ")"

    if f['type'] == 'enum':
        spec += f": one of [{', '.join(f['values'])}]"
    elif f['type'] == 'multi_enum':
        values_str = ', '.join(f['values'])
        spec += f": array, select all that apply from [{values_str}]"
        if f.get('allow_other'):
            spec += '. Add unlisted values if clearly applicable.'
    elif f['type'] == 'boolean':
        spec += ": true or false"
    elif f['type'] == 'integer':
        spec += ": integer number"

    if f.get('description'):
        spec += f"\n  {f['description']}"

    return spec


def _field_json_example(f: Dict[str, Any]) -> Any:
    """Return a JSON-compatible example value for a field."""
    if f['type'] == 'boolean':
        return False
    elif f['type'] == 'enum':
        return f['values'][0] if f.get('values') else ""
    elif f['type'] == 'multi_enum':
        return [f['values'][0]] if f.get('values') else []
    elif f['type'] in ('number', 'integer'):
        return 0
    else:
        return "..."


def generate_prompt_template(
    common_fields: List[Dict[str, Any]],
    specific_fields: List[Dict[str, Any]],
    research_question: str = "",
    template_key: str = "primary_research"
) -> str:
    """
    Generate a complete extraction prompt from field definitions.

    This is called when:
    1. Creating a new schema (initial generation)
    2. User clicks "Regenerate Prompt" after changing fields

    The generated prompt is then editable by the user.

    Args:
        common_fields: List of template field definitions (primary research or review)
        specific_fields: List of specific field definitions
        research_question: Optional research question for context
        template_key: 'primary_research' or 'review' — controls prompt intro text

    Returns:
        Complete prompt template with {pmid}, {title}, {year}, {content} placeholders
    """
    all_fields = common_fields + specific_fields

    # Build the field specification block
    field_block = '\n'.join(_format_field_spec(f) for f in all_fields)

    # Build the JSON example
    json_example = {f['name']: _field_json_example(f) for f in all_fields}
    json_block = json.dumps(json_example, indent=2)

    # Template-specific intro
    if template_key == 'review':
        task_intro = "You are extracting data from a **review article** (narrative review, systematic review, meta-analysis, or scoping review). Focus on what the review synthesizes across the literature — consensus findings, identified gaps, contradictions, and future directions."
    else:
        task_intro = "You are extracting data from a **primary research paper**. Focus on the specific study design, methodology, findings, and their implications."

    template = f'''You are a scientific literature analyst conducting a systematic review on Parkinson's Disease research.

## Task
{task_intro}

Be precise and conservative — only include information explicitly stated in the text. If information for a field is not available, use null.

## Research Context
{research_question if research_question else "General Parkinson's Disease literature analysis."}

## Paper Information
**PMID**: {{pmid}}
**Title**: {{title}}
**Year**: {{year}}

## Paper Content
{{content}}

## Extraction Fields

{field_block}

## Output Format
Respond ONLY with a JSON object. No additional text, no markdown fences. Example structure:

{json_block}'''

    return template


def generate_primary_research_prompt(
    common_fields: List[Dict[str, Any]],
    specific_fields: List[Dict[str, Any]],
    research_question: str = "",
) -> str:
    """
    Generate primary research extraction prompt with multi-label methodology
    types and conditional type-specific field activation (spec Section 4).

    Unlike generate_prompt_template() which creates a flat field list,
    this creates a multi-step prompt where:
    - Step 1: Classify methodology types (multi-label)
    - Step 2: Extract common fields
    - Step 3: Extract type-specific fields (conditional on Step 1)
    - Step 4: Extract corpus-specific fields

    Args:
        common_fields: The 5 common fields from TEMPLATE_PRIMARY_RESEARCH
        specific_fields: Corpus-specific fields from the field library
        research_question: Research question for context

    Returns:
        Complete prompt template with {pmid}, {title}, {year}, {content} placeholders
    """
    # Common fields block
    common_block = '\n'.join(_format_field_spec(f) for f in common_fields)

    # Type-specific fields blocks
    type_blocks = []
    for mtype, fields in PRIMARY_TYPE_SPECIFIC_FIELDS.items():
        type_label = {
            'clinical': 'CLINICAL (interventional human studies)',
            'observational': 'OBSERVATIONAL (non-interventional human studies)',
            'animal': 'ANIMAL (in vivo non-human studies)',
            'laboratory': 'LABORATORY (in vitro / ex vivo studies)',
            'computational': 'COMPUTATIONAL (in silico studies)',
        }[mtype]
        field_specs = '\n'.join(_format_field_spec(f) for f in fields)
        type_blocks.append(f"### {type_label}\n{field_specs}")
    type_fields_block = '\n\n'.join(type_blocks)

    # Corpus-specific fields block
    corpus_block = ""
    if specific_fields:
        corpus_block = (
            "\n## STEP 4: Corpus-Specific Fields\n\n"
            + '\n'.join(_format_field_spec(f) for f in specific_fields)
        )

    # Build JSON example with ALL fields
    json_example = {}
    for f in common_fields:
        json_example[f['name']] = _field_json_example(f)
    for fields in PRIMARY_TYPE_SPECIFIC_FIELDS.values():
        for f in fields:
            if f['name'] not in json_example:
                json_example[f['name']] = None
    for f in specific_fields:
        json_example[f['name']] = _field_json_example(f)
    json_block = json.dumps(json_example, indent=2)

    rq_context = research_question if research_question else "General Parkinson's Disease literature analysis."

    template = f'''You are a scientific literature analyst extracting structured data from a primary research paper about Parkinson's Disease research.

## Research Context
{rq_context}

## Paper Information
**PMID**: {{pmid}}
**Title**: {{title}}
**Year**: {{year}}

## Paper Content
{{content}}

## STEP 1: Determine Methodology Types

Read the paper and determine which research methodology types it uses. Select ALL that apply:
- **clinical**: interventional human studies (trials, therapeutic interventions)
- **observational**: non-interventional human studies (GWAS, case-control, cohort, family linkage, genetic epidemiology, biomarker studies)
- **animal**: in vivo non-human studies (transgenic models, toxin models)
- **laboratory**: in vitro / ex vivo studies (cell culture, biochemistry, protein assays, iPSC, gene editing)
- **computational**: in silico studies (bioinformatics, molecular dynamics, statistical modeling, network analysis)

Most papers use ONE type. Some use TWO or THREE (e.g., a GWAS paper that also does functional validation in cell lines = observational + laboratory). Select multiple only when the paper genuinely performs research of both types, not when it merely references other work.

## STEP 2: Common Fields (always required)

{common_block}

## STEP 3: Type-Specific Fields

Fill the fields ONLY for the methodology types you selected in Step 1.
Leave all other type-specific fields as null.

For example, if you selected ["observational", "computational"], fill:
- All Observational fields
- All Computational fields
- Leave Clinical, Animal, and Laboratory fields as null

{type_fields_block}
{corpus_block}

## Output Format
Respond ONLY with a JSON object. No additional text, no markdown fences. Use null for fields where information is not available. Do not fabricate data.

Example structure:

{json_block}'''

    return template


class ExtractionManager:
    """Manages schema-based extraction from corpus papers."""

    def __init__(self, db_connection=None, llm_client: Optional[LLMClient] = None):
        """
        Initialize ExtractionManager.

        Args:
            db_connection: Database connection or callable
            llm_client: Optional pre-configured LLM client
        """
        self._conn_factory = db_connection if callable(db_connection) else (lambda: db_connection or db_connect())
        self._llm = llm_client

    def _conn(self):
        return self._conn_factory()

    def _get_llm(self, provider: str = 'deepseek', model: Optional[str] = None) -> LLMClient:
        """Get or create LLM client."""
        if self._llm:
            return self._llm
        return LLMClient(provider=provider, model=model)

    # =========================================================================
    # Schema Management
    # =========================================================================

    def list_schemas(self) -> List[Dict[str, Any]]:
        """List available extraction schemas."""
        with self._conn() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute("""
                    SELECT schema_id, name, description, is_active, created_at, updated_at
                    FROM reviews.extraction_schemas
                    ORDER BY name
                """)
                return [dict(row) for row in cur.fetchall()]

    def get_schema(self, schema_id: int) -> Optional[Dict[str, Any]]:
        """Get schema details including prompt template and fields."""
        with self._conn() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute("""
                    SELECT * FROM reviews.extraction_schemas WHERE schema_id = %s
                """, (schema_id,))
                row = cur.fetchone()
                return dict(row) if row else None

    def get_schema_by_name(self, name: str) -> Optional[Dict[str, Any]]:
        """Get schema by name."""
        with self._conn() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute("""
                    SELECT * FROM reviews.extraction_schemas WHERE name = %s
                """, (name,))
                row = cur.fetchone()
                return dict(row) if row else None

    def get_effective_fields(self, schema_id: int) -> List[Dict[str, Any]]:
        """
        Return the complete field list: common + specific.
        Used for prompt building and response parsing.
        """
        schema = self.get_schema(schema_id)
        if not schema:
            return COMMON_FIELDS.copy()

        common = schema.get('common_fields') or COMMON_FIELDS
        specific = schema.get('specific_fields') or []

        # Backward compatibility: if common_fields is NULL,
        # fall back to output_fields
        if not schema.get('common_fields') and schema.get('output_fields'):
            return schema['output_fields']  # legacy path

        return list(common) + list(specific)

    def get_field_pool(self, category: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Get available fields from the field pool.

        Args:
            category: Optional filter by category (clinical, animal, mechanism, etc.)

        Returns:
            List of field definitions from the pool
        """
        with self._conn() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                if category:
                    cur.execute("""
                        SELECT * FROM reviews.field_pool
                        WHERE category = %s
                        ORDER BY sort_order, name
                    """, (category,))
                else:
                    cur.execute("""
                        SELECT * FROM reviews.field_pool
                        ORDER BY category, sort_order, name
                    """)
                return [dict(row) for row in cur.fetchall()]

    def add_to_field_pool(
        self,
        category: str,
        name: str,
        display_name: str,
        field_type: str,
        values: Optional[List[str]] = None,
        allow_other: bool = False,
        description: str = "",
        sort_order: int = 100
    ) -> int:
        """
        Add a new field to the field pool.

        Args:
            category: Field category (clinical, animal, mechanism, compound, pd_biology, general)
            name: Field name (snake_case)
            display_name: Human-readable label
            field_type: Type (text, enum, multi_enum, boolean, number)
            values: For enum/multi_enum, list of allowed values
            allow_other: For multi_enum, allow free-text other values
            description: Field description
            sort_order: Display order within category

        Returns:
            field_id of the created field

        Raises:
            Exception if field name already exists
        """
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO reviews.field_pool
                        (category, name, display_name, type, values, allow_other, description, sort_order)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING field_id
                """, (
                    category,
                    name,
                    display_name,
                    field_type,
                    json.dumps(values) if values else None,
                    allow_other,
                    description,
                    sort_order
                ))
                field_id = cur.fetchone()[0]
                conn.commit()
                return field_id

    def get_corpus_schema(self, corpus_id: int) -> Optional[int]:
        """
        Get the schema_id bound to a corpus.

        Returns:
            schema_id if bound, None otherwise
        """
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT schema_id FROM reviews.corpus_definitions
                    WHERE corpus_id = %s
                """, (corpus_id,))
                row = cur.fetchone()
                return row[0] if row and row[0] else None

    def bind_schema_to_corpus(self, corpus_id: int, schema_id: int) -> bool:
        """
        Bind a schema to a corpus (one corpus, one schema).

        Returns:
            True if binding was successful
        """
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    UPDATE reviews.corpus_definitions
                    SET schema_id = %s
                    WHERE corpus_id = %s
                    RETURNING corpus_id
                """, (schema_id, corpus_id))
                result = cur.fetchone()
                conn.commit()
                return result is not None

    def create_schema(
        self,
        name: str,
        description: str,
        prompt_template: str,
        output_fields: Optional[List[Dict[str, Any]]] = None,
        common_fields: Optional[List[Dict[str, Any]]] = None,
        specific_fields: Optional[List[Dict[str, Any]]] = None
    ) -> int:
        """
        Create new extraction schema. Returns schema_id.

        Args:
            name: Schema name
            description: Schema description
            prompt_template: LLM prompt template
            output_fields: Legacy field list (for backward compatibility)
            common_fields: Standardized common fields (defaults to COMMON_FIELDS)
            specific_fields: Corpus-specific fields

        Returns:
            The created schema_id
        """
        # Use new structure if provided, otherwise fall back to output_fields
        if common_fields is None and specific_fields is None and output_fields:
            # Legacy mode
            common_json = None
            specific_json = None
            output_json = json.dumps(output_fields)
        else:
            # New mode
            common_json = json.dumps(common_fields or COMMON_FIELDS)
            specific_json = json.dumps(specific_fields or [])
            output_json = None

        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO reviews.extraction_schemas
                        (name, description, prompt_template, output_fields,
                         common_fields, specific_fields, version)
                    VALUES (%s, %s, %s, %s, %s, %s, 1)
                    RETURNING schema_id
                """, (name, description, prompt_template, output_json,
                      common_json, specific_json))
                schema_id = cur.fetchone()[0]
                conn.commit()
                return schema_id

    def update_schema(self, schema_id: int, increment_version: bool = True, **updates) -> bool:
        """
        Update existing schema.

        Args:
            schema_id: Schema to update
            increment_version: Whether to increment version (default True)
            **updates: Fields to update

        Returns:
            True if update was successful
        """
        allowed_fields = ['name', 'description', 'prompt_template', 'output_fields',
                          'is_active', 'common_fields', 'specific_fields']
        set_clauses = []
        params = []

        for field, value in updates.items():
            if field in allowed_fields:
                set_clauses.append(f"{field} = %s")
                if field in ('output_fields', 'common_fields', 'specific_fields'):
                    params.append(json.dumps(value) if value is not None else None)
                else:
                    params.append(value)

        if not set_clauses:
            return False

        set_clauses.append("updated_at = NOW()")

        # Increment version on content changes
        if increment_version:
            set_clauses.append("version = version + 1")

        params.append(schema_id)

        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(f"""
                    UPDATE reviews.extraction_schemas
                    SET {', '.join(set_clauses)}
                    WHERE schema_id = %s
                    RETURNING schema_id
                """, params)
                result = cur.fetchone()
                conn.commit()
                return result is not None

    def delete_schema(self, schema_id: int) -> bool:
        """Delete schema (soft delete by setting is_active=False)."""
        return self.update_schema(schema_id, is_active=False)

    # =========================================================================
    # Extraction Deletion
    # =========================================================================

    def delete_extraction(self, corpus_id: int, pmid: str) -> bool:
        """Delete a single extraction by corpus_id and pmid.

        Args:
            corpus_id: The corpus ID
            pmid: The PMID of the paper to delete extraction for

        Returns:
            True if deletion was successful, False otherwise
        """
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    DELETE FROM reviews.extractions
                    WHERE corpus_id = %s AND pmid = %s
                    RETURNING extraction_id
                """, (corpus_id, pmid))
                result = cur.fetchone()
                conn.commit()
                return result is not None

    def delete_all_extractions(self, corpus_id: int) -> int:
        """Delete all extractions for a corpus.

        Args:
            corpus_id: The corpus ID

        Returns:
            Number of extractions deleted
        """
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    DELETE FROM reviews.extractions
                    WHERE corpus_id = %s
                    RETURNING extraction_id
                """, (corpus_id,))
                deleted = len(cur.fetchall())
                conn.commit()
                return deleted

    # =========================================================================
    # Extraction Execution
    # =========================================================================

    def run_extraction(
        self,
        corpus_id: int,
        schema_id: int,
        provider: str = 'deepseek',
        limit: Optional[int] = None,
        skip_existing: bool = True,
        progress_callback: Optional[Callable[[int, int, int], None]] = None,
        rate_limit_seconds: float = 1.0,
        pmid_filter: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Run extraction on corpus papers.

        Args:
            corpus_id: Target corpus
            schema_id: Extraction schema to use
            provider: LLM provider ('deepseek', 'anthropic', 'openai', 'kimi')
            limit: Max papers to process (None = all)
            skip_existing: Skip papers already extracted
            progress_callback: Function(current, total, pmid) for progress updates
            rate_limit_seconds: Delay between API calls
            pmid_filter: Only process these specific PMIDs (optional)

        Returns:
            {
                'processed': int,
                'skipped': int,
                'errors': int,
                'error_details': [{pmid, error}]
            }
        """
        # Get schema
        schema = self.get_schema(schema_id)
        if not schema:
            raise ValueError(f"Schema {schema_id} not found")

        # Freeze schema at batch start for traceability
        schema_version = schema.get('version', 1)
        schema_snapshot = {
            'prompt_template': schema.get('prompt_template'),
            'common_fields': schema.get('common_fields'),
            'specific_fields': schema.get('specific_fields'),
            'output_fields': schema.get('output_fields'),  # backward compat
            'version': schema_version
        }

        # Get effective fields for parsing (common + specific, or legacy output_fields)
        effective_fields = self.get_effective_fields(schema_id)

        # Get papers to process
        papers = self._get_papers_to_extract(corpus_id, skip_existing, limit, pmid_filter)

        if not papers:
            return {
                'processed': 0,
                'skipped': 0,
                'errors': 0,
                'error_details': []
            }

        # Initialize LLM
        llm = self._get_llm(provider, model)
        print(f"[INFO] Starting extraction of {len(papers)} papers using provider: {provider}, model: {model or 'default'}")

        # Process papers
        processed = 0
        skipped = 0
        errors = 0
        error_details = []
        total = len(papers)

        for i, paper in enumerate(papers):
            pmid = paper['pmid']

            try:
                # Get paper content (chunks or abstract fallback)
                content, extraction_source = self._get_paper_content(pmid)

                if not content:
                    skipped += 1
                    continue

                # Build prompt
                prompt = self._build_extraction_prompt(
                    schema['prompt_template'],
                    pmid=pmid,
                    title=paper.get('title', ''),
                    year=paper.get('year'),
                    content=content
                )

                # Call LLM
                print(f"[DEBUG] Calling {provider} API for PMID {pmid}...")
                try:
                    response = llm.chat(prompt, temperature=0.1, max_tokens=2000)
                    print(f"[DEBUG] {provider} API responded for PMID {pmid}")
                except Exception as llm_error:
                    error_msg = f'LLM error: {type(llm_error).__name__}: {str(llm_error)[:200]}'
                    print(f"[ERROR] PMID {pmid}: {error_msg}")
                    errors += 1
                    error_details.append({'pmid': pmid, 'error': error_msg})
                    continue

                if not response:
                    errors += 1
                    error_details.append({'pmid': pmid, 'error': 'Empty LLM response'})
                    continue

                # Parse response using effective fields
                try:
                    extraction = self._parse_extraction_response(response, effective_fields)
                except Exception as parse_error:
                    errors += 1
                    error_details.append({'pmid': pmid, 'error': f'Parse error: {type(parse_error).__name__}: {str(parse_error)[:150]}'})
                    continue

                print(f"[DEBUG] PMID {pmid}: response length={len(response)}, extraction={'OK' if extraction else 'FAILED'}")

                if extraction:
                    # Save extraction with schema snapshot
                    self._save_extraction(
                        corpus_id=corpus_id,
                        schema_id=schema_id,
                        pmid=pmid,
                        title=paper.get('title'),
                        year=paper.get('year'),
                        extraction=extraction,
                        provider=provider,
                        model=llm.model if hasattr(llm, 'model') else None,
                        schema_version=schema_version,
                        schema_snapshot=schema_snapshot
                    )
                    processed += 1
                else:
                    errors += 1
                    # Show first 100 chars of response for debugging
                    resp_preview = (response[:100] + '...') if response and len(response) > 100 else response
                    error_details.append({'pmid': pmid, 'error': f'Failed to parse: {repr(resp_preview)}'})

            except Exception as e:
                errors += 1
                # Print full traceback to console for debugging
                print(f"[ERROR] PMID {pmid}: {type(e).__name__}: {e}")
                traceback.print_exc()
                error_details.append({'pmid': pmid, 'error': f'{type(e).__name__}: {str(e)[:200]}'})

            # Progress callback
            if progress_callback:
                progress_callback(i + 1, total, pmid)

            # Rate limiting
            if i < total - 1:
                time.sleep(rate_limit_seconds)

        return {
            'processed': processed,
            'skipped': skipped,
            'errors': errors,
            'error_details': error_details
        }

    def run_extraction_adhoc(
        self,
        corpus_id: int,
        prompt_template: str,
        common_fields: List[Dict[str, Any]],
        specific_fields: List[Dict[str, Any]],
        provider: str = 'deepseek',
        model: Optional[str] = None,
        limit: Optional[int] = None,
        skip_existing: bool = True,
        progress_callback: Optional[Callable[[int, int, int], None]] = None,
        rate_limit_seconds: float = 1.0,
        pmid_filter: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Run extraction on corpus papers using ad-hoc field configuration.

        This is the preferred method for new extractions - no saved schema required.
        The field configuration is captured in each extraction's schema_snapshot.

        Args:
            corpus_id: Target corpus
            prompt_template: LLM prompt template with {pmid}, {title}, {year}, {content} placeholders
            common_fields: Common field definitions (typically COMMON_FIELDS)
            specific_fields: Corpus-specific field definitions
            provider: LLM provider ('deepseek', 'anthropic', 'openai', 'kimi')
            limit: Max papers to process (None = all)
            skip_existing: Skip papers already extracted
            progress_callback: Function(current, total, pmid) for progress updates
            rate_limit_seconds: Delay between API calls
            pmid_filter: Only process these specific PMIDs (optional)

        Returns:
            {
                'processed': int,
                'skipped': int,
                'errors': int,
                'error_details': [{pmid, error}]
            }
        """
        # Build schema snapshot for traceability
        schema_snapshot = {
            'prompt_template': prompt_template,
            'common_fields': common_fields,
            'specific_fields': specific_fields,
            'version': 1  # Ad-hoc extractions are always version 1
        }

        # Get effective fields for parsing
        effective_fields = list(common_fields) + list(specific_fields)

        # Get papers to process
        papers = self._get_papers_to_extract(corpus_id, skip_existing, limit, pmid_filter)

        if not papers:
            return {
                'processed': 0,
                'skipped': 0,
                'errors': 0,
                'error_details': []
            }

        # Initialize LLM
        llm = self._get_llm(provider, model=model)

        # Process papers
        processed = 0
        skipped = 0
        errors = 0
        error_details = []
        total = len(papers)

        for i, paper in enumerate(papers):
            pmid = paper['pmid']

            try:
                # Get paper content (chunks or abstract fallback)
                content, extraction_source = self._get_paper_content(pmid)

                if not content:
                    skipped += 1
                    continue

                # Build prompt
                prompt = self._build_extraction_prompt(
                    prompt_template,
                    pmid=pmid,
                    title=paper.get('title', ''),
                    year=paper.get('year'),
                    content=content
                )

                # Call LLM
                try:
                    response = llm.chat(prompt, temperature=0.1, max_tokens=2000)
                except Exception as llm_error:
                    errors += 1
                    error_details.append({'pmid': pmid, 'error': f'LLM error: {type(llm_error).__name__}: {str(llm_error)[:150]}'})
                    continue

                if not response:
                    errors += 1
                    error_details.append({'pmid': pmid, 'error': 'Empty LLM response'})
                    continue

                # Parse response using effective fields
                try:
                    extraction = self._parse_extraction_response(response, effective_fields)
                except Exception as parse_error:
                    errors += 1
                    error_details.append({'pmid': pmid, 'error': f'Parse error: {type(parse_error).__name__}: {str(parse_error)[:150]}'})
                    continue

                print(f"[DEBUG] PMID {pmid}: response length={len(response)}, extraction={'OK' if extraction else 'FAILED'}")

                if extraction:
                    # Save extraction with schema snapshot (schema_id=None for ad-hoc)
                    self._save_extraction_adhoc(
                        corpus_id=corpus_id,
                        pmid=pmid,
                        title=paper.get('title'),
                        year=paper.get('year'),
                        extraction=extraction,
                        provider=provider,
                        model=llm.model if hasattr(llm, 'model') else None,
                        schema_snapshot=schema_snapshot,
                        extraction_source=extraction_source,
                        prompt_used=prompt,
                    )
                    processed += 1
                else:
                    errors += 1
                    resp_preview = (response[:100] + '...') if response and len(response) > 100 else response
                    error_details.append({'pmid': pmid, 'error': f'Failed to parse: {repr(resp_preview)}'})

            except Exception as e:
                errors += 1
                print(f"[ERROR] PMID {pmid}: {type(e).__name__}: {e}")
                traceback.print_exc()
                error_details.append({'pmid': pmid, 'error': f'{type(e).__name__}: {str(e)[:200]}'})

            # Progress callback
            if progress_callback:
                progress_callback(i + 1, total, pmid)

            # Rate limiting
            if i < total - 1:
                time.sleep(rate_limit_seconds)

        return {
            'processed': processed,
            'skipped': skipped,
            'errors': errors,
            'error_details': error_details
        }

    def _save_extraction_adhoc(
        self,
        corpus_id: int,
        pmid: int,
        title: Optional[str],
        year: Optional[int],
        extraction: Dict[str, Any],
        provider: str,
        model: Optional[str],
        schema_snapshot: Dict[str, Any],
        extraction_source: str = 'fulltext',
        prompt_used: Optional[str] = None,
    ):
        """
        Save ad-hoc extraction to database (no schema_id).

        The schema configuration is fully captured in schema_snapshot.
        """
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO reviews.extractions
                        (corpus_id, schema_id, pmid, title, year, extraction,
                         extraction_confidence, extraction_notes, llm_provider, llm_model,
                         schema_version, schema_snapshot, extraction_source, prompt_used)
                    VALUES (%s, NULL, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (corpus_id, pmid) DO UPDATE SET
                        schema_id = NULL,
                        extraction = EXCLUDED.extraction,
                        extraction_confidence = EXCLUDED.extraction_confidence,
                        extraction_notes = EXCLUDED.extraction_notes,
                        llm_provider = EXCLUDED.llm_provider,
                        llm_model = EXCLUDED.llm_model,
                        schema_version = EXCLUDED.schema_version,
                        schema_snapshot = EXCLUDED.schema_snapshot,
                        extraction_source = EXCLUDED.extraction_source,
                        prompt_used = EXCLUDED.prompt_used,
                        extracted_at = NOW()
                """, (
                    corpus_id, pmid, title, year,
                    json.dumps(extraction.get('data', extraction)),
                    extraction.get('confidence', 'medium'),
                    extraction.get('notes'),
                    provider, model,
                    1,  # version 1 for ad-hoc
                    json.dumps(schema_snapshot),
                    extraction_source,
                    prompt_used,
                ))
                conn.commit()

    def get_extraction_status(self, corpus_id: int) -> Dict[str, Any]:
        """
        Get extraction progress for corpus.

        Returns:
            {
                'total_papers': int,
                'extracted': int,
                'pending': int,
                'by_confidence': {'high': int, 'medium': int, 'low': int}
            }
        """
        with self._conn() as conn:
            with conn.cursor() as cur:
                # Total papers in corpus
                cur.execute("""
                    SELECT COUNT(*) FROM reviews.corpus_papers
                    WHERE corpus_id = %s AND NOT manually_excluded
                """, (corpus_id,))
                total = cur.fetchone()[0]

                # Extracted count
                cur.execute("""
                    SELECT COUNT(*) FROM reviews.extractions
                    WHERE corpus_id = %s
                """, (corpus_id,))
                extracted = cur.fetchone()[0]

                # By confidence
                cur.execute("""
                    SELECT extraction_confidence, COUNT(*)
                    FROM reviews.extractions
                    WHERE corpus_id = %s
                    GROUP BY extraction_confidence
                """, (corpus_id,))
                by_confidence = {'high': 0, 'medium': 0, 'low': 0}
                for row in cur.fetchall():
                    if row[0] in by_confidence:
                        by_confidence[row[0]] = row[1]

                return {
                    'total_papers': total,
                    'extracted': extracted,
                    'pending': total - extracted,
                    'by_confidence': by_confidence
                }

    def get_extractions(
        self,
        corpus_id: int,
        schema_id: Optional[int] = None,
        limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Get extraction results for corpus."""
        with self._conn() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                query = """
                    SELECT * FROM reviews.extractions
                    WHERE corpus_id = %s
                """
                params = [corpus_id]

                if schema_id:
                    query += " AND schema_id = %s"
                    params.append(schema_id)

                query += " ORDER BY extracted_at DESC"

                if limit:
                    query += " LIMIT %s"
                    params.append(limit)

                cur.execute(query, params)
                return [dict(row) for row in cur.fetchall()]

    def export_extractions(
        self,
        corpus_id: int,
        format: str = 'json'
    ) -> str:
        """Export extractions as JSON or CSV."""
        extractions = self.get_extractions(corpus_id)

        if format == 'json':
            return json.dumps(extractions, indent=2, default=str)

        elif format == 'csv':
            if not extractions:
                return ""

            # Flatten extraction JSON for CSV
            rows = []
            for ext in extractions:
                row = {
                    'pmid': ext['pmid'],
                    'title': ext.get('title', ''),
                    'year': ext.get('year', ''),
                    'extraction_confidence': ext.get('extraction_confidence', ''),
                    'extracted_at': ext.get('extracted_at', '')
                }
                # Add extraction fields
                extraction_data = ext.get('extraction', {})
                if isinstance(extraction_data, str):
                    extraction_data = json.loads(extraction_data)
                for key, value in extraction_data.items():
                    if isinstance(value, dict):
                        row[key] = json.dumps(value)
                    else:
                        row[key] = value
                rows.append(row)

            # Build CSV
            if not rows:
                return ""

            headers = list(rows[0].keys())
            lines = [','.join(headers)]
            for row in rows:
                values = []
                for h in headers:
                    val = str(row.get(h, ''))
                    # Escape CSV values
                    if ',' in val or '"' in val or '\n' in val:
                        val = '"' + val.replace('"', '""') + '"'
                    values.append(val)
                lines.append(','.join(values))

            return '\n'.join(lines)

        else:
            raise ValueError(f"Unknown format: {format}")

    # =========================================================================
    # Internal Methods
    # =========================================================================

    def get_corpus_papers(
        self,
        corpus_id: int,
        limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Get all papers in a corpus for selection UI."""
        with self._conn() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                query = """
                    SELECT p.pmid, pp.title, pp.year
                    FROM reviews.corpus_papers p
                    JOIN pubmed.papers pp ON p.pmid::text = pp.pmid
                    WHERE p.corpus_id = %s AND NOT p.manually_excluded
                    ORDER BY pp.year DESC
                """
                params = [corpus_id]
                if limit:
                    query += " LIMIT %s"
                    params.append(limit)

                cur.execute(query, params)
                return [dict(row) for row in cur.fetchall()]

    def _get_papers_to_extract(
        self,
        corpus_id: int,
        skip_existing: bool,
        limit: Optional[int],
        pmid_filter: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """Get papers from corpus that need extraction."""
        with self._conn() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                if skip_existing:
                    query = """
                        SELECT p.pmid, pp.title, pp.year
                        FROM reviews.corpus_papers p
                        JOIN pubmed.papers pp ON p.pmid::text = pp.pmid
                        WHERE p.corpus_id = %s
                          AND NOT p.manually_excluded
                          AND NOT EXISTS (
                              SELECT 1 FROM reviews.extractions e
                              WHERE e.corpus_id = p.corpus_id AND e.pmid = p.pmid
                          )
                    """
                else:
                    query = """
                        SELECT p.pmid, pp.title, pp.year
                        FROM reviews.corpus_papers p
                        JOIN pubmed.papers pp ON p.pmid::text = pp.pmid
                        WHERE p.corpus_id = %s AND NOT p.manually_excluded
                    """

                params = [corpus_id]

                # Filter by specific PMIDs if provided
                if pmid_filter:
                    query += " AND p.pmid::text = ANY(%s::text[])"
                    params.append(pmid_filter)

                query += " ORDER BY pp.year DESC"

                if limit:
                    query += " LIMIT %s"
                    params.append(limit)

                cur.execute(query, params)
                return [dict(row) for row in cur.fetchall()]

    def _get_paper_content(self, pmid: int) -> tuple[Optional[str], str]:
        """Get paper content from fulltext chunks or abstract fallback.

        Returns:
            (content, source) where source is 'fulltext' or 'abstract_only'.
            Returns (None, 'abstract_only') if no content available.
        """
        with self._conn() as conn:
            with conn.cursor() as cur:
                # Check for imported fulltext
                cur.execute("""
                    SELECT 1 FROM ops.fulltexts
                    WHERE pmid = %s AND imported = true
                    LIMIT 1
                """, (str(pmid),))
                has_fulltext = cur.fetchone() is not None

                if has_fulltext:
                    # Get fulltext chunks
                    cur.execute("""
                        SELECT c.text FROM ops.chunks c
                        JOIN pubmed.papers p ON p.paper_id = c.paper_id
                        WHERE p.pmid = %s
                        ORDER BY c.chunk_id
                    """, (str(pmid),))
                    chunks = [row[0] for row in cur.fetchall()]

                    if chunks:
                        max_chars = 15000
                        content = ""
                        for chunk in chunks:
                            if len(content) + len(chunk) > max_chars:
                                break
                            content += chunk + "\n\n"
                        if content.strip():
                            return content.strip(), 'fulltext'

                # Fallback to abstract
                cur.execute("""
                    SELECT abstract FROM pubmed.papers WHERE pmid = %s
                """, (str(pmid),))
                row = cur.fetchone()
                if row and row[0]:
                    return row[0], 'abstract_only'

                return None, 'abstract_only'

    def _build_extraction_prompt(
        self,
        template: str,
        pmid: int,
        title: str,
        year: Optional[int],
        content: str
    ) -> str:
        """Build extraction prompt from template.

        Uses explicit replacement instead of .format() to avoid conflicts
        with JSON curly braces in the template.
        """
        result = template
        result = result.replace('{pmid}', str(pmid))
        result = result.replace('{title}', title or "Unknown")
        result = result.replace('{year}', str(year) if year else "Unknown")
        result = result.replace('{content}', content)
        return result

    def _parse_extraction_response(
        self,
        response: str,
        output_fields: List[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """Parse LLM response into structured extraction."""
        if not response:
            return None

        # Try to extract JSON from response
        try:
            json_str = None

            # Clean the response first - remove any leading/trailing whitespace and newlines
            cleaned_response = response.strip() if response else ''

            # Look for JSON block in markdown
            json_match = re.search(r'```json\s*(.*?)\s*```', cleaned_response, re.DOTALL)
            if json_match:
                json_str = json_match.group(1).strip()
            else:
                # Try to find JSON object with braces anywhere in response
                json_match = re.search(r'\{.*\}', cleaned_response, re.DOTALL)
                if json_match:
                    json_str = json_match.group(0)
                else:
                    # LLM returned JSON without braces - wrap it
                    # Look for patterns like "key": value anywhere in the text
                    key_match = re.search(r'"[^"]+"\s*:', cleaned_response)
                    if key_match:
                        # Find from first key to end and wrap with braces
                        start_pos = key_match.start()
                        json_str = '{' + cleaned_response[start_pos:] + '}'
                    else:
                        return None

            if not json_str:
                return None

            # Clean up common issues
            json_str = json_str.strip()
            # Remove trailing commas before closing braces (common LLM error)
            json_str = re.sub(r',\s*}', '}', json_str)
            json_str = re.sub(r',\s*]', ']', json_str)

            # Try to parse
            extraction = json.loads(json_str)
            print(f"[DEBUG] Parsed JSON type: {type(extraction).__name__}, keys: {list(extraction.keys()) if isinstance(extraction, dict) else 'N/A'}")

            # Ensure we have a dict
            if not isinstance(extraction, dict):
                print(f"[DEBUG] Expected dict but got {type(extraction).__name__}")
                return None

            # Extract confidence if present
            confidence = extraction.pop('extraction_confidence', 'medium')
            notes = extraction.pop('extraction_notes', None)

            return {
                'data': extraction,
                'confidence': confidence,
                'notes': notes
            }

        except (json.JSONDecodeError, AttributeError, KeyError, TypeError) as e:
            # Log the parsing error for debugging
            print(f"[DEBUG] Parse error: {type(e).__name__}: {e}")
            return None

    def _save_extraction(
        self,
        corpus_id: int,
        schema_id: int,
        pmid: int,
        title: Optional[str],
        year: Optional[int],
        extraction: Dict[str, Any],
        provider: str,
        model: Optional[str],
        schema_version: Optional[int] = None,
        schema_snapshot: Optional[Dict[str, Any]] = None
    ):
        """
        Save extraction to database with optional schema snapshot.

        Args:
            corpus_id: Corpus ID
            schema_id: Schema ID used for extraction
            pmid: Paper PMID
            title: Paper title
            year: Publication year
            extraction: Extraction data
            provider: LLM provider used
            model: LLM model used
            schema_version: Version of schema at extraction time
            schema_snapshot: Complete schema snapshot for traceability
        """
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO reviews.extractions
                        (corpus_id, schema_id, pmid, title, year, extraction,
                         extraction_confidence, extraction_notes, llm_provider, llm_model,
                         schema_version, schema_snapshot)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (corpus_id, pmid) DO UPDATE SET
                        schema_id = EXCLUDED.schema_id,
                        extraction = EXCLUDED.extraction,
                        extraction_confidence = EXCLUDED.extraction_confidence,
                        extraction_notes = EXCLUDED.extraction_notes,
                        llm_provider = EXCLUDED.llm_provider,
                        llm_model = EXCLUDED.llm_model,
                        schema_version = EXCLUDED.schema_version,
                        schema_snapshot = EXCLUDED.schema_snapshot,
                        extracted_at = NOW()
                """, (
                    corpus_id, schema_id, pmid, title, year,
                    json.dumps(extraction.get('data', extraction)),
                    extraction.get('confidence', 'medium'),
                    extraction.get('notes'),
                    provider, model,
                    schema_version,
                    json.dumps(schema_snapshot) if schema_snapshot else None
                ))
                conn.commit()


def estimate_extraction_cost(
    paper_count: int,
    provider: str = 'deepseek',
    avg_tokens_per_paper: int = 2000
) -> Dict[str, float]:
    """
    Estimate cost of running extraction.

    Args:
        paper_count: Number of papers to extract
        provider: LLM provider
        avg_tokens_per_paper: Estimated tokens per paper

    Returns:
        {
            'input_tokens': int,
            'output_tokens': int,
            'estimated_cost_usd': float
        }
    """
    # Approximate pricing per 1K tokens (as of 2025)
    pricing = {
        'deepseek': {'input': 0.0001, 'output': 0.0002},
        'anthropic': {'input': 0.003, 'output': 0.015},  # Claude Sonnet 4.5
        'openai': {'input': 0.0015, 'output': 0.002},
        'kimi': {'input': 0.0005, 'output': 0.0015},  # Moonshot v1 pricing
    }

    rates = pricing.get(provider, pricing['deepseek'])

    input_tokens = paper_count * avg_tokens_per_paper
    output_tokens = paper_count * 500  # ~500 tokens per extraction response

    cost = (input_tokens / 1000 * rates['input']) + (output_tokens / 1000 * rates['output'])

    return {
        'input_tokens': input_tokens,
        'output_tokens': output_tokens,
        'estimated_cost_usd': round(cost, 2)
    }
