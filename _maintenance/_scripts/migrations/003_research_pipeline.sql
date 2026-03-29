-- Migration: Research Pipeline Rebuild
-- Date: 2026-03-10
-- Spec: 20260310_SciAI_Implementation_Guideline.md v3.1
-- Description: Creates tables for Knowledge Map, Research Questions,
--              Batch Synthesis, Meta-Synthesis. ALTERs corpus tables
--              for tier tracking and lifecycle management.

-- ============================================================================
-- 1. NEW TABLE: ops.knowledge_areas (Level 1 grouping)
-- ============================================================================

CREATE TABLE IF NOT EXISTS ops.knowledge_areas (
    area_id         SERIAL PRIMARY KEY,
    name            TEXT NOT NULL UNIQUE,
    description     TEXT,
    cluster_ids     INTEGER[] NOT NULL,
    display_order   INTEGER DEFAULT 0,
    color           TEXT,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

COMMENT ON TABLE ops.knowledge_areas IS
    'Level 1 grouping of MeSH-derived collections. 15 Areas mapping to 85 clusters.';

-- ============================================================================
-- 2. NEW TABLE: reviews.research_questions (persistent question anchor)
-- ============================================================================

CREATE TABLE IF NOT EXISTS reviews.research_questions (
    question_id     SERIAL PRIMARY KEY,
    question_text   TEXT NOT NULL,
    cluster_ids     INTEGER[],
    last_mode       TEXT CHECK (last_mode IN ('quick', 'research', 'systematic')),
    corpus_id       INTEGER REFERENCES reviews.corpus_definitions(corpus_id),
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    updated_at      TIMESTAMPTZ DEFAULT NOW()
);

COMMENT ON TABLE reviews.research_questions IS
    'Persistent research questions that anchor the Research panel across sessions.';

-- ============================================================================
-- 3. NEW TABLE: reviews.batch_syntheses (per-batch synthesis results)
-- ============================================================================

CREATE TABLE IF NOT EXISTS reviews.batch_syntheses (
    synthesis_id        SERIAL PRIMARY KEY,
    corpus_id           INTEGER NOT NULL REFERENCES reviews.corpus_definitions(corpus_id),
    batch_label         TEXT NOT NULL,
    batch_method        TEXT NOT NULL CHECK (batch_method IN ('review', 'primary')),
    batch_cluster_id    INTEGER,
    pmids               BIGINT[] NOT NULL,
    synthesis_text      TEXT NOT NULL,
    uncited_pmids       BIGINT[],
    llm_provider        TEXT,
    llm_model           TEXT,
    created_at          TIMESTAMPTZ DEFAULT NOW()
);

COMMENT ON TABLE reviews.batch_syntheses IS
    'Per-batch synthesis results from B3 Step 3. One row per batch per synthesis run.';

CREATE INDEX IF NOT EXISTS idx_batch_syntheses_corpus
    ON reviews.batch_syntheses(corpus_id);

-- ============================================================================
-- 4. NEW TABLE: reviews.meta_syntheses (meta-synthesis + report)
-- ============================================================================

CREATE TABLE IF NOT EXISTS reviews.meta_syntheses (
    meta_id                 SERIAL PRIMARY KEY,
    corpus_id               INTEGER NOT NULL REFERENCES reviews.corpus_definitions(corpus_id),
    question_id             INTEGER REFERENCES reviews.research_questions(question_id),
    batch_synthesis_ids     INTEGER[] NOT NULL,
    synthesis_text          TEXT NOT NULL,
    report_markdown         TEXT,
    llm_provider            TEXT,
    llm_model               TEXT,
    created_at              TIMESTAMPTZ DEFAULT NOW()
);

COMMENT ON TABLE reviews.meta_syntheses IS
    'Meta-synthesis across batches + assembled report. One row per synthesis run.';

CREATE INDEX IF NOT EXISTS idx_meta_syntheses_corpus
    ON reviews.meta_syntheses(corpus_id);

-- ============================================================================
-- 5. ALTER: reviews.corpus_definitions (knowledge scope + lifecycle)
-- ============================================================================

ALTER TABLE reviews.corpus_definitions
    ADD COLUMN IF NOT EXISTS cluster_ids       INTEGER[],
    ADD COLUMN IF NOT EXISTS question_id       INTEGER
        REFERENCES reviews.research_questions(question_id),
    ADD COLUMN IF NOT EXISTS knowledge_scope   TEXT,
    ADD COLUMN IF NOT EXISTS built_at          TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS last_updated_at   TIMESTAMPTZ;

COMMENT ON COLUMN reviews.corpus_definitions.cluster_ids IS
    'Collection scope: cluster_ids from ops.mesh_clusters used to build this corpus.';
COMMENT ON COLUMN reviews.corpus_definitions.question_id IS
    'Link to the research question that created this corpus.';
COMMENT ON COLUMN reviews.corpus_definitions.built_at IS
    'Timestamp when corpus was first completed (user confirmed "Corpus is complete").';
COMMENT ON COLUMN reviews.corpus_definitions.last_updated_at IS
    'Timestamp of most recent delta update.';

-- ============================================================================
-- 6. ALTER: reviews.corpus_papers (tier tracking)
-- ============================================================================

ALTER TABLE reviews.corpus_papers
    ADD COLUMN IF NOT EXISTS discovery_tier     INTEGER
        CHECK (discovery_tier IN (1, 2, 3, 4)),
    ADD COLUMN IF NOT EXISTS discovery_method   TEXT
        CHECK (discovery_method IN
            ('keyword+semantic', 'keyword_only', 'semantic_only', 'manual')),
    ADD COLUMN IF NOT EXISTS llm_relevance      TEXT
        CHECK (llm_relevance IN ('relevant', 'marginal', 'not_relevant')),
    ADD COLUMN IF NOT EXISTS in_scope           BOOLEAN DEFAULT true;

COMMENT ON COLUMN reviews.corpus_papers.discovery_tier IS
    'Which retrieval tier found this paper (1=highest confidence, 4=long tail).';
COMMENT ON COLUMN reviews.corpus_papers.discovery_method IS
    'How this paper was discovered: both searches, keyword only, semantic only, or manual.';

-- ============================================================================
-- 7. POPULATE: ops.knowledge_areas (15 Areas)
-- ============================================================================
-- Cluster IDs are mapped from 20260309_knowledge_map_L1_L2.md to actual
-- ops.mesh_clusters.cluster_id values (resolution 5.0 run).
--
-- Mapping was verified by matching topic labels between doc and DB.
-- 4 clusters are unassigned: C20 (Blood-Brain Barrier), C25 (Opioid Receptors),
-- C27 (CRISPR/Dopaminergic Neurons), C72 (Brain Injuries).
-- Colors: ColorBrewer Set3 + Paired qualitative palette (15-class).

INSERT INTO ops.knowledge_areas (name, description, cluster_ids, display_order, color)
VALUES
  ('Genetics',
   '~25K papers | 10 collections',
   ARRAY[44,34,53,63,40,76,69,39,49,61], 1, '#8DD3C7'),

  ('Environmental Influences',
   '~2,700 papers | 3 collections',
   ARRAY[37,54,1], 2, '#FFFFB3'),

  ('Neuroinflammation',
   '~4,600 papers | 1 collection',
   ARRAY[32], 3, '#BEBADA'),

  ('Related Neurological Diseases',
   '~12,300 papers | 5 collections',
   ARRAY[0,9,71,77,28], 4, '#FB8072'),

  ('Clinical Neuroimaging & Neuromodulation',
   '~24,500 papers | 8 collections (includes Synaptic Transmission)',
   ARRAY[22,48,81,58,83,55,75,56], 5, '#80B1D3'),

  ('Movement Disorders & Motor Function',
   '~18,200 papers | 3 collections',
   ARRAY[65,4,7], 6, '#FDB462'),

  ('Pharmacotherapy',
   '~18,500 papers | 5 collections',
   ARRAY[2,14,59,45,84], 7, '#B3DE69'),

  ('Non-Motor Symptoms',
   '~24,800 papers | 6 collections',
   ARRAY[64,24,18,70,21,62], 8, '#FCCDE5'),

  ('Alpha-Synuclein & Proteinopathies',
   '~8,900 papers | 3 collections',
   ARRAY[46,36,52], 9, '#D9D9D9'),

  ('Lifestyle & Epidemiological Factors',
   '~6,100 papers | 3 collections',
   ARRAY[29,35,26], 10, '#BC80BD'),

  ('Cellular Mechanisms & Pathways',
   '~16,200 papers | 17 collections (includes Sex, Iron, Aging)',
   ARRAY[5,17,3,31,41,68,23,66,79,33,50,12,6,47,16,19,78], 11, '#CCEBC5'),

  ('Mitochondria & Energy Metabolism',
   '~1,800 papers | 1 collection',
   ARRAY[15], 12, '#FFED6F'),

  ('Biomarkers & Diagnostic Technologies',
   '~3,500 papers | 5 collections',
   ARRAY[11,8,60,42,10], 13, '#E41A1C'),

  ('Sleep & Circadian Disorders',
   '~3,000 papers | 1 collection',
   ARRAY[43], 14, '#377EB8'),

  ('Models & Computational Methods',
   '~4,600 papers | 10 collections',
   ARRAY[38,74,82,13,67,57,30,73,80,51], 15, '#4DAF4A')

ON CONFLICT (name) DO UPDATE SET
    cluster_ids = EXCLUDED.cluster_ids,
    description = EXCLUDED.description,
    display_order = EXCLUDED.display_order,
    color = EXCLUDED.color;

-- ============================================================================
-- 8. VERIFICATION QUERIES (run after migration)
-- ============================================================================

-- Check 15 areas exist
-- SELECT area_id, name, array_length(cluster_ids, 1) AS n_collections, display_order
-- FROM ops.knowledge_areas ORDER BY display_order;

-- Check all assigned clusters are valid mesh_clusters
-- SELECT ka.name, unnest(ka.cluster_ids) AS cid
-- FROM ops.knowledge_areas ka
-- WHERE NOT EXISTS (
--     SELECT 1 FROM ops.mesh_clusters mc
--     WHERE mc.cluster_id = ANY(ka.cluster_ids)
-- );

-- Check total assigned clusters = 81 (85 total - 4 unassigned)
-- SELECT COUNT(DISTINCT cid) FROM (
--     SELECT unnest(cluster_ids) AS cid FROM ops.knowledge_areas
-- ) sub;
