"""
Streamlit UI components for ad-hoc extraction field configuration.

Implements:
- Template Selection: Primary Research or Review template (radio selector)
- Section A: Template Fields (read-only, determined by selected template)
- Section B: Corpus-Specific Fields (field library selection + custom)
- Section C: Prompt Template (auto-generated with template-specific intro, editable)

No persistent schema storage - configuration is used directly for extraction
and captured in the extraction's schema_snapshot for traceability.
"""
from __future__ import annotations

import json
from typing import Optional, Dict, Any, List

import pandas as pd
import streamlit as st

from reviews.extraction_manager import (
    ExtractionManager,
    COMMON_FIELDS,
    COMMON_FIELD_NAMES,
    TEMPLATES,
    generate_prompt_template,
    generate_primary_research_prompt,
    PRIMARY_TYPE_SPECIFIC_FIELDS,
)


def render_field_configurator(
    corpus_name: str = "",
    research_question: str = "",
    key_prefix: str = "field_config",
    forced_template: str | None = None,
) -> Optional[Dict[str, Any]]:
    """
    Render ad-hoc field configuration UI.

    Returns a complete extraction configuration dict when user clicks "Apply",
    or None if configuration is incomplete/cancelled.

    Args:
        corpus_name: Name of the corpus for context
        research_question: Research question for prompt generation
        key_prefix: Prefix for Streamlit widget keys
        forced_template: If set ('primary_research' or 'review'), skip the
            template radio and use this template directly.

    Returns:
        Dict with 'common_fields', 'specific_fields', 'prompt_template'
        or None if not ready
    """
    manager = ExtractionManager()

    st.markdown("### Configure Extraction Fields")
    if corpus_name:
        st.caption(f"For corpus: **{corpus_name}**")

    # =========================================================================
    # TEMPLATE SELECTION
    # =========================================================================
    template_key_state = f"{key_prefix}_template"

    if forced_template:
        # Caller already chose the schema — skip the radio
        if st.session_state.get(template_key_state) != forced_template:
            st.session_state[template_key_state] = forced_template
        active_template_key = forced_template
    else:
        if template_key_state not in st.session_state:
            st.session_state[template_key_state] = 'primary_research'

        template_options = [t['name'] for t in TEMPLATES.values()]
        template_keys = list(TEMPLATES.keys())
        current_idx = template_keys.index(st.session_state[template_key_state])

        selected_label = st.radio(
            "Extraction Template",
            template_options,
            index=current_idx,
            key=f"{key_prefix}_template_radio",
            horizontal=True
        )
        new_template_key = template_keys[template_options.index(selected_label)]

        if new_template_key != st.session_state[template_key_state]:
            st.session_state[template_key_state] = new_template_key
            st.session_state[f"{key_prefix}_prompt_edited"] = False
            template_fields = TEMPLATES[new_template_key]['fields']
            _regenerate_prompt_if_needed(
                key_prefix, st.session_state.get(f"{key_prefix}_specific_fields", []),
                research_question, template_fields, new_template_key
            )
            st.rerun()

        active_template_key = st.session_state[template_key_state]

    template_fields = TEMPLATES[active_template_key]['fields']
    template_name = TEMPLATES[active_template_key]['name']

    # =========================================================================
    # SECTION A: Template Fields (read-only)
    # =========================================================================
    with st.expander(f"Template Fields: {template_name} (always included)", expanded=False):
        st.caption(f"These {len(template_fields)} standardized fields are included in every extraction using this template.")

        common_df = pd.DataFrame([
            {
                'Field': f['name'],
                'Type': f['type'],
                'Required': '✓' if f.get('required') else '',
                'Description': f.get('description', '')[:80]
            }
            for f in template_fields
        ])
        st.dataframe(common_df, hide_index=True, use_container_width=True)

    # =========================================================================
    # SECTION A2: Type-Specific Fields (primary research only, read-only)
    # =========================================================================
    if active_template_key == 'primary_research':
        with st.expander("Type-Specific Fields (auto-included per methodology)", expanded=False):
            st.caption(
                "These fields are automatically included in the extraction prompt. "
                "The LLM fills only the fields matching the methodology types it identifies."
            )
            for mtype, mfields in PRIMARY_TYPE_SPECIFIC_FIELDS.items():
                st.markdown(f"**{mtype.title()}** ({len(mfields)} fields)")
                type_df = pd.DataFrame([
                    {
                        'Field': f['name'],
                        'Type': f['type'],
                        'Description': f.get('description', '')[:80]
                    }
                    for f in mfields
                ])
                st.dataframe(type_df, hide_index=True, use_container_width=True)

    # =========================================================================
    # SECTION B: Corpus-Specific Fields
    # =========================================================================
    st.markdown("#### Specific Fields")
    st.caption("Select from the field pool or create custom fields")

    # Initialize specific fields state
    if f"{key_prefix}_specific_fields" not in st.session_state:
        st.session_state[f"{key_prefix}_specific_fields"] = []

    specific_fields = st.session_state[f"{key_prefix}_specific_fields"]

    # Get field pool from database
    field_pool = manager.get_field_pool()

    # Group pool fields by category
    pool_by_category = {}
    for field in field_pool:
        cat = field['category']
        if cat not in pool_by_category:
            pool_by_category[cat] = []
        pool_by_category[cat].append(field)

    # Track which pool fields are already selected
    selected_pool_names = {f['name'] for f in specific_fields if not f.get('is_custom')}

    # Field pool selection UI
    st.markdown("#### Field Library")
    category_order = ['clinical', 'animal', 'mechanism', 'genetics', 'review_analytics']
    category_labels = {
        'clinical': 'CLINICAL / Human Studies',
        'animal': 'ANIMAL Studies',
        'mechanism': 'MECHANISM / Physiology',
        'genetics': 'GENETICS',
        'review_analytics': 'REVIEW ANALYTICS'
    }

    for cat in category_order:
        if cat not in pool_by_category:
            continue

        # Review Analytics only shown when review template is active
        if cat == 'review_analytics' and active_template_key != 'review':
            continue

        cat_fields = pool_by_category[cat]
        cat_label = category_labels.get(cat, cat.upper())

        with st.expander(f"{cat_label} ({len(cat_fields)} fields)", expanded=False):
            cols = st.columns(3)

            for i, field in enumerate(cat_fields):
                col_idx = i % 3
                with cols[col_idx]:
                    is_selected = field['name'] in selected_pool_names
                    checkbox_val = st.checkbox(
                        field['display_name'],
                        value=is_selected,
                        key=f"{key_prefix}_pool_{field['name']}",
                        help=field.get('description', '')
                    )

                    if checkbox_val and field['name'] not in selected_pool_names:
                        # Add to specific fields
                        pool_field = {
                            'name': field['name'],
                            'display_name': field['display_name'],
                            'type': field['type'],
                            'required': False,
                            'description': field.get('description'),
                            'is_custom': False
                        }
                        if field.get('values'):
                            vals = field['values']
                            if isinstance(vals, str):
                                vals = json.loads(vals)
                            pool_field['values'] = vals
                        if field.get('allow_other'):
                            pool_field['allow_other'] = True

                        specific_fields.append(pool_field)
                        selected_pool_names.add(field['name'])
                        st.session_state[f"{key_prefix}_specific_fields"] = specific_fields
                        _regenerate_prompt_if_needed(
                            key_prefix, specific_fields, research_question,
                            template_fields, active_template_key
                        )
                        st.rerun()

                    elif not checkbox_val and field['name'] in selected_pool_names:
                        # Remove from specific fields
                        specific_fields = [f for f in specific_fields if f['name'] != field['name']]
                        selected_pool_names.discard(field['name'])
                        st.session_state[f"{key_prefix}_specific_fields"] = specific_fields
                        _regenerate_prompt_if_needed(
                            key_prefix, specific_fields, research_question,
                            template_fields, active_template_key
                        )
                        st.rerun()

    # Selected specific fields display
    st.markdown("**Selected specific fields:**")
    if not specific_fields:
        st.caption("No specific fields selected yet. Using common fields only.")
    else:
        for i, field in enumerate(specific_fields):
            col1, col2, col3 = st.columns([3, 1, 1])
            with col1:
                type_info = field['type']
                if field['type'] == 'multi_enum' and field.get('allow_other'):
                    type_info += " + other"
                st.markdown(f"• **{field['name']}** ({type_info})")
            with col2:
                if field.get('is_custom'):
                    st.caption("custom")
            with col3:
                if st.button("✕", key=f"{key_prefix}_remove_{i}", help="Remove field"):
                    specific_fields.pop(i)
                    st.session_state[f"{key_prefix}_specific_fields"] = specific_fields
                    _regenerate_prompt_if_needed(
                        key_prefix, specific_fields, research_question,
                        template_fields, active_template_key
                    )
                    st.rerun()

    # Custom field creation
    _render_custom_field_section(manager, key_prefix, specific_fields, research_question)

    st.divider()

    # =========================================================================
    # SECTION C: Prompt Template
    # =========================================================================
    st.markdown("#### Prompt Template")

    # Initialize prompt state
    if f"{key_prefix}_prompt" not in st.session_state:
        if active_template_key == 'primary_research':
            initial_prompt = generate_primary_research_prompt(
                template_fields, specific_fields, research_question
            )
        else:
            initial_prompt = generate_prompt_template(
                template_fields, specific_fields, research_question, active_template_key
            )
        st.session_state[f"{key_prefix}_prompt"] = initial_prompt
        st.session_state[f"{key_prefix}_template_input"] = initial_prompt

    if f"{key_prefix}_prompt_edited" not in st.session_state:
        st.session_state[f"{key_prefix}_prompt_edited"] = False

    col_regen, col_status = st.columns([1, 3])
    with col_regen:
        if st.button("🔄 Regenerate", key=f"{key_prefix}_regenerate", help="Regenerate prompt from current fields"):
            if active_template_key == 'primary_research':
                new_prompt = generate_primary_research_prompt(
                    template_fields, specific_fields, research_question
                )
            else:
                new_prompt = generate_prompt_template(
                    template_fields, specific_fields, research_question, active_template_key
                )
            st.session_state[f"{key_prefix}_prompt"] = new_prompt
            st.session_state[f"{key_prefix}_template_input"] = new_prompt
            st.session_state[f"{key_prefix}_prompt_edited"] = False
            st.rerun()

    with col_status:
        if st.session_state.get(f"{key_prefix}_prompt_edited"):
            st.caption("⚠️ Manually edited — field changes won't auto-update")
        else:
            st.caption("✓ Auto-updates when fields change")

    with st.expander("Available Placeholders", expanded=False):
        st.markdown("""
        - `{pmid}` - PubMed ID
        - `{title}` - Paper title
        - `{year}` - Publication year
        - `{content}` - Paper content
        """)

    prompt_template = st.text_area(
        "Prompt Template",
        value=st.session_state[f"{key_prefix}_prompt"],
        height=300,
        key=f"{key_prefix}_template_input",
        label_visibility="collapsed"
    )

    # Detect manual edits
    if prompt_template != st.session_state[f"{key_prefix}_prompt"]:
        st.session_state[f"{key_prefix}_prompt"] = prompt_template
        st.session_state[f"{key_prefix}_prompt_edited"] = True

    # Return configuration
    return {
        'template_key': active_template_key,
        'common_fields': template_fields,
        'specific_fields': specific_fields,
        'prompt_template': prompt_template
    }


def _regenerate_prompt_if_needed(
    key_prefix: str, specific_fields: List, research_question: str,
    template_fields: List = None, template_key: str = "primary_research"
):
    """Regenerate prompt if not manually edited."""
    if not st.session_state.get(f"{key_prefix}_prompt_edited"):
        if template_fields is None:
            template_fields = COMMON_FIELDS
        if template_key == 'primary_research':
            new_prompt = generate_primary_research_prompt(
                template_fields, specific_fields, research_question
            )
        else:
            new_prompt = generate_prompt_template(
                template_fields, specific_fields, research_question, template_key
            )
        st.session_state[f"{key_prefix}_prompt"] = new_prompt
        # Also update the text_area widget's key to ensure it picks up the new value
        st.session_state[f"{key_prefix}_template_input"] = new_prompt


def _render_custom_field_section(
    manager: ExtractionManager,
    key_prefix: str,
    specific_fields: List,
    research_question: str
):
    """Render custom field creation section with Save to Pool option."""

    with st.expander("➕ Add Custom Field"):
        custom_name = st.text_input(
            "Field Name (snake_case)",
            key=f"{key_prefix}_custom_name",
            placeholder="e.g., dose_response"
        )

        col1, col2 = st.columns(2)
        with col1:
            custom_type = st.selectbox(
                "Type",
                ['text', 'enum', 'multi_enum', 'boolean', 'number'],
                key=f"{key_prefix}_custom_type"
            )
        with col2:
            custom_category = st.selectbox(
                "Category (for pool)",
                ['clinical', 'animal', 'mechanism', 'genetics', 'review_analytics'],
                key=f"{key_prefix}_custom_category"
            )

        custom_desc = st.text_input(
            "Description",
            key=f"{key_prefix}_custom_desc",
            placeholder="Brief description of what this field captures"
        )

        custom_values = []
        allow_other = False
        if custom_type in ('enum', 'multi_enum'):
            custom_values_str = st.text_input(
                "Values (comma-separated)",
                key=f"{key_prefix}_custom_values",
                placeholder="e.g., low, medium, high"
            )
            custom_values = [v.strip() for v in custom_values_str.split(',') if v.strip()]
            if custom_type == 'multi_enum':
                allow_other = st.checkbox("Allow 'other' values", key=f"{key_prefix}_custom_allow_other")

        col_add, col_save = st.columns(2)

        with col_add:
            if st.button("Add to Extraction", key=f"{key_prefix}_add_custom", use_container_width=True):
                if _add_custom_field(key_prefix, specific_fields, custom_name, custom_type,
                                    custom_desc, custom_values, allow_other, research_question):
                    st.rerun()

        with col_save:
            if st.button("Add & Save to Pool", key=f"{key_prefix}_save_to_pool",
                        use_container_width=True, type="secondary"):
                if _add_custom_field(key_prefix, specific_fields, custom_name, custom_type,
                                    custom_desc, custom_values, allow_other, research_question,
                                    save_to_pool=True, manager=manager, category=custom_category):
                    st.rerun()


def _add_custom_field(
    key_prefix: str,
    specific_fields: List,
    custom_name: str,
    custom_type: str,
    custom_desc: str,
    custom_values: List,
    allow_other: bool,
    research_question: str,
    save_to_pool: bool = False,
    manager: Optional[ExtractionManager] = None,
    category: str = 'clinical'
) -> bool:
    """Add a custom field. Returns True if successful."""

    if not custom_name:
        st.error("Field name is required")
        return False

    if custom_name in COMMON_FIELD_NAMES:
        st.error(f"'{custom_name}' is a common field name and cannot be used")
        return False

    # Check for duplicates
    existing_names = {f['name'] for f in specific_fields}
    if custom_name in existing_names:
        st.error(f"Field '{custom_name}' already exists")
        return False

    # Validate enum values
    if custom_type in ('enum', 'multi_enum') and not custom_values:
        st.error("Enum fields require at least one value")
        return False

    # Create field
    new_field = {
        'name': custom_name,
        'display_name': custom_name.replace('_', ' ').title(),
        'type': custom_type,
        'required': False,
        'description': custom_desc,
        'is_custom': True
    }
    if custom_values:
        new_field['values'] = custom_values
    if allow_other:
        new_field['allow_other'] = True

    # Add to specific fields
    specific_fields.append(new_field)
    st.session_state[f"{key_prefix}_specific_fields"] = specific_fields
    _regenerate_prompt_if_needed(key_prefix, specific_fields, research_question)

    # Save to pool if requested
    if save_to_pool and manager:
        try:
            manager.add_to_field_pool(
                category=category,
                name=custom_name,
                display_name=new_field['display_name'],
                field_type=custom_type,
                values=custom_values if custom_values else None,
                allow_other=allow_other,
                description=custom_desc
            )
            st.success(f"Added '{custom_name}' to extraction and saved to pool")
        except Exception as e:
            st.warning(f"Added to extraction but failed to save to pool: {e}")
    else:
        st.success(f"Added custom field: {custom_name}")

    return True


def format_field_definition(field: Dict[str, Any]) -> str:
    """
    Format a field definition as documentation text.

    Used for schema annex in reports.
    """
    lines = []

    # Field header
    type_info = field['type']
    if field.get('required'):
        type_info += ", required"
    lines.append(f"- **{field['name']}** ({type_info})")

    # Type-specific details
    if field['type'] == 'enum' and field.get('values'):
        lines.append(f"  Values: {', '.join(field['values'])}")
    elif field['type'] == 'multi_enum' and field.get('values'):
        vals = ', '.join(field['values'])
        other = " (+ other allowed)" if field.get('allow_other') else ""
        lines.append(f"  Values: {vals}{other}")
    elif field['type'] == 'boolean':
        lines.append("  Values: true, false")

    # Description
    if field.get('description'):
        lines.append(f"  {field['description']}")

    return '\n'.join(lines)


def generate_schema_documentation(
    common_fields: List[Dict[str, Any]],
    specific_fields: List[Dict[str, Any]],
    research_question: str = ""
) -> str:
    """
    Generate complete schema documentation for report annex.

    Documents all fields in a consistent format suitable for
    inclusion in extraction reports.
    """
    lines = [
        "## Extraction Schema",
        "",
        "This extraction used the following field definitions:",
        ""
    ]

    if research_question:
        lines.extend([
            "### Research Context",
            "",
            research_question,
            ""
        ])

    # Common fields
    lines.extend([
        "### Common Fields (Standardized)",
        "",
        "These fields are included in every extraction:",
        ""
    ])

    for field in common_fields:
        lines.append(format_field_definition(field))
        lines.append("")

    # Type-specific fields (primary research with new methodology template)
    has_methodology_types = any(
        f.get('name') == 'methodology_types' for f in common_fields
    )
    if has_methodology_types:
        lines.extend([
            "### Type-Specific Fields (Conditional on Methodology)",
            "",
            "These fields are filled only when the paper uses the corresponding methodology:",
            ""
        ])
        for mtype, mfields in PRIMARY_TYPE_SPECIFIC_FIELDS.items():
            lines.append(f"#### {mtype.title()}")
            lines.append("")
            for field in mfields:
                lines.append(format_field_definition(field))
                lines.append("")

    # Specific fields
    if specific_fields:
        lines.extend([
            "### Corpus-Specific Fields",
            "",
            "Additional fields configured for this extraction:",
            ""
        ])

        for field in specific_fields:
            lines.append(format_field_definition(field))
            lines.append("")
    else:
        lines.extend([
            "### Corpus-Specific Fields",
            "",
            "*No additional fields configured — using common fields only.*",
            ""
        ])

    return '\n'.join(lines)


def clear_field_configuration(key_prefix: str = "field_config"):
    """Clear all field configuration state."""
    keys_to_clear = [
        f"{key_prefix}_template",
        f"{key_prefix}_template_radio",
        f"{key_prefix}_specific_fields",
        f"{key_prefix}_prompt",
        f"{key_prefix}_prompt_edited",
        f"{key_prefix}_template_input",
        f"{key_prefix}_custom_name",
        f"{key_prefix}_custom_type",
        f"{key_prefix}_custom_category",
        f"{key_prefix}_custom_desc",
        f"{key_prefix}_custom_values",
        f"{key_prefix}_custom_allow_other"
    ]
    for k in keys_to_clear:
        if k in st.session_state:
            del st.session_state[k]
