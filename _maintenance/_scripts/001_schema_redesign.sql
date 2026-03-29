-- Migration: Extraction Schema Redesign
-- Date: 2026-02-10
-- Description: Adds common/specific field separation, schema versioning,
--              corpus-schema binding, and field pool table

-- ============================================================================
-- 1. Modify reviews.extraction_schemas
-- ============================================================================

ALTER TABLE reviews.extraction_schemas
  ADD COLUMN IF NOT EXISTS version INTEGER DEFAULT 1,
  ADD COLUMN IF NOT EXISTS common_fields JSONB,
  ADD COLUMN IF NOT EXISTS specific_fields JSONB;

-- common_fields and specific_fields replace the current output_fields column.
-- output_fields is kept for backward compatibility but should no longer be written to.
-- On read, if common_fields IS NULL, fall back to output_fields (migration path).

COMMENT ON COLUMN reviews.extraction_schemas.common_fields IS
  'Standardized fields present in every extraction (study type, relevance, etc.)';
COMMENT ON COLUMN reviews.extraction_schemas.specific_fields IS
  'Corpus-specific fields selected from pool or custom-created';
COMMENT ON COLUMN reviews.extraction_schemas.version IS
  'Incremented on every save. Used for snapshot reference.';

-- ============================================================================
-- 2. Add schema_id to reviews.corpus_definitions
-- ============================================================================

ALTER TABLE reviews.corpus_definitions
  ADD COLUMN IF NOT EXISTS schema_id INTEGER REFERENCES reviews.extraction_schemas(schema_id);

COMMENT ON COLUMN reviews.corpus_definitions.schema_id IS
  'The extraction schema bound to this corpus. One corpus, one schema.';

-- ============================================================================
-- 3. Add schema snapshot to reviews.extractions
-- ============================================================================

ALTER TABLE reviews.extractions
  ADD COLUMN IF NOT EXISTS schema_version INTEGER,
  ADD COLUMN IF NOT EXISTS schema_snapshot JSONB;

COMMENT ON COLUMN reviews.extractions.schema_version IS
  'Version of the schema at time of extraction';
COMMENT ON COLUMN reviews.extractions.schema_snapshot IS
  'Complete schema (prompt + fields) frozen at extraction time';

-- ============================================================================
-- 4. Create field pool table
-- ============================================================================

CREATE TABLE IF NOT EXISTS reviews.field_pool (
  field_id SERIAL PRIMARY KEY,
  category TEXT NOT NULL,          -- 'clinical', 'animal', 'mechanism', 'compound', 'pd_biology', 'general'
  name TEXT NOT NULL UNIQUE,       -- snake_case field name
  display_name TEXT NOT NULL,      -- Human-readable label
  type TEXT NOT NULL,              -- 'text', 'enum', 'boolean', 'number', 'multi_enum'
  values JSONB,                    -- For enum/multi_enum: array of allowed values
  allow_other BOOLEAN DEFAULT FALSE, -- For multi_enum: allow free-text "other"
  description TEXT,
  sort_order INTEGER DEFAULT 0
);

-- ============================================================================
-- 5. Seed the field pool
-- ============================================================================

INSERT INTO reviews.field_pool (category, name, display_name, type, values, allow_other, description, sort_order) VALUES
-- Clinical / Human Studies
('clinical', 'sample_size', 'Sample Size', 'number', NULL, FALSE, 'Number of participants/subjects', 10),
('clinical', 'study_design', 'Study Design', 'enum', '["RCT", "cohort", "case_control", "cross_sectional", "case_series", "case_report"]', FALSE, 'Clinical study design type', 20),
('clinical', 'population', 'Population', 'text', NULL, FALSE, 'Study population description (e.g., early-stage PD, Hoehn & Yahr 1-2)', 30),
('clinical', 'intervention', 'Intervention', 'text', NULL, FALSE, 'Treatment or intervention studied', 40),
('clinical', 'outcome_measures', 'Outcome Measures', 'text', NULL, FALSE, 'Primary and secondary outcome measures', 50),
('clinical', 'adverse_effects', 'Adverse Effects', 'text', NULL, FALSE, 'Reported adverse effects or safety concerns', 60),

-- Animal / In Vivo
('animal', 'species', 'Species', 'enum', '["mouse", "rat", "drosophila", "c_elegans", "zebrafish", "primate", "other"]', FALSE, 'Animal species used', 10),
('animal', 'pd_model', 'PD Model', 'enum', '["MPTP", "6-OHDA", "rotenone", "alpha_synuclein_overexpression", "genetic", "other"]', FALSE, 'Parkinson''s disease model used', 20),
('animal', 'dose_regimen', 'Dose Regimen', 'text', NULL, FALSE, 'Dosing schedule and amounts', 30),

-- Mechanism / Pathway
('mechanism', 'target_protein', 'Target Protein', 'text', NULL, FALSE, 'Primary protein target', 10),
('mechanism', 'pathway', 'Pathway', 'text', NULL, FALSE, 'Signaling pathway (e.g., PI3K/Akt, NF-kB, autophagy)', 20),
('mechanism', 'mechanism_of_action', 'Mechanism of Action', 'text', NULL, FALSE, 'How the intervention/compound works', 30),
('mechanism', 'biomarkers_measured', 'Biomarkers Measured', 'text', NULL, FALSE, 'Biomarkers assessed in the study', 40),

-- Compound / Drug
('compound', 'compound_name', 'Compound Name', 'text', NULL, FALSE, 'Name of compound or drug studied', 10),
('compound', 'compound_class', 'Compound Class', 'text', NULL, FALSE, 'Drug class (e.g., GLP-1 agonist, kinase inhibitor)', 20),
('compound', 'development_stage', 'Development Stage', 'enum', '["preclinical", "phase_1", "phase_2", "phase_3", "approved", "withdrawn"]', FALSE, 'Current development stage', 30),

-- PD Biology Dimensions (multi-select with "other")
('pd_biology', 'physiological_component', 'Physiological Component', 'multi_enum', '["mitochondria", "membranes", "cytoplasm", "synapse", "axon", "endoplasmic_reticulum", "lysosome", "nucleus"]', TRUE, 'Cellular/physiological structures involved', 10),
('pd_biology', 'pathological_process', 'Pathological Process', 'multi_enum', '["oxidative_stress", "neuroinflammation", "protein_aggregation", "apoptosis", "autophagy", "mutation", "excitotoxicity", "calcium_dysregulation"]', TRUE, 'Disease processes studied', 20),
('pd_biology', 'key_particles', 'Key Particles', 'multi_enum', '["alpha_synuclein", "lewy_bodies", "tau_protein", "amyloid_beta", "dopamine", "LRRK2", "parkin", "PINK1", "DJ-1", "GBA"]', TRUE, 'Key proteins/molecules/particles', 30),
('pd_biology', 'therapeutic_action', 'Therapeutic Action', 'multi_enum', '["neuroprotection", "neuroregeneration", "dopamine_substitution", "aggregation_inhibition", "anti_inflammatory", "antioxidant", "gene_therapy", "cell_therapy"]', TRUE, 'Type of therapeutic action', 40),

-- General
('general', 'finding_direction', 'Finding Direction', 'enum', '["positive", "negative", "mixed", "inconclusive"]', FALSE, 'Overall direction of findings', 10),
('general', 'effect_size', 'Effect Size', 'text', NULL, FALSE, 'Reported effect size or magnitude', 20),
('general', 'statistical_significance', 'Statistical Significance', 'text', NULL, FALSE, 'p-values or confidence intervals reported', 30),
('general', 'comparators', 'Comparators', 'text', NULL, FALSE, 'Control group or comparison condition', 40)
ON CONFLICT (name) DO NOTHING;

-- ============================================================================
-- 6. Create indexes for efficient queries
-- ============================================================================

CREATE INDEX IF NOT EXISTS idx_field_pool_category ON reviews.field_pool(category);
CREATE INDEX IF NOT EXISTS idx_corpus_schema_id ON reviews.corpus_definitions(schema_id);
CREATE INDEX IF NOT EXISTS idx_extractions_schema_version ON reviews.extractions(schema_version);
