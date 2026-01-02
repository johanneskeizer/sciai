-- Website Monitoring Schema
-- Refactored architecture: PostgreSQL stores metadata, Weaviate stores fulltext+vectors

-- Create schema
CREATE SCHEMA IF NOT EXISTS website_monitoring;

-- ============================================================================
-- Table: websites
-- Stores website configurations and scraping metadata
-- ============================================================================
CREATE TABLE IF NOT EXISTS website_monitoring.websites (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    url TEXT NOT NULL,
    type TEXT NOT NULL,  -- research, news, foundation, clinical_trials
    priority INT NOT NULL DEFAULT 5,
    enabled BOOLEAN NOT NULL DEFAULT true,
    verify_ssl BOOLEAN NOT NULL DEFAULT true,
    selectors JSONB,  -- CSS selectors configuration
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_scraped_at TIMESTAMPTZ,
    scrape_count INT NOT NULL DEFAULT 0,
    UNIQUE(url)
);

CREATE INDEX IF NOT EXISTS idx_websites_enabled ON website_monitoring.websites(enabled);
CREATE INDEX IF NOT EXISTS idx_websites_type ON website_monitoring.websites(type);
CREATE INDEX IF NOT EXISTS idx_websites_priority ON website_monitoring.websites(priority DESC);

COMMENT ON TABLE website_monitoring.websites IS 'Website configurations for monitoring';
COMMENT ON COLUMN website_monitoring.websites.selectors IS 'JSON object with CSS selectors: articles, title, date, content, link';

-- ============================================================================
-- Table: articles
-- Stores article metadata and tracking (NO fulltext content)
-- ============================================================================
CREATE TABLE IF NOT EXISTS website_monitoring.articles (
    id BIGSERIAL PRIMARY KEY,
    website_id INT NOT NULL REFERENCES website_monitoring.websites(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    url TEXT NOT NULL,
    content_hash TEXT NOT NULL,  -- SHA256 of URL for deduplication
    publication_date DATE,
    discovered_at TIMESTAMPTZ NOT NULL DEFAULT now(),

    -- Fulltext fetch tracking
    fulltext_fetched BOOLEAN NOT NULL DEFAULT false,
    fulltext_fetched_at TIMESTAMPTZ,
    fulltext_word_count INT,
    fetch_error TEXT,  -- Store error message if fetch failed
    fetch_attempts INT NOT NULL DEFAULT 0,

    -- Weaviate sync tracking
    synced_to_weaviate BOOLEAN NOT NULL DEFAULT false,
    synced_at TIMESTAMPTZ,
    weaviate_uuid UUID,

    UNIQUE(content_hash)
);

CREATE INDEX IF NOT EXISTS idx_articles_website ON website_monitoring.articles(website_id);
CREATE INDEX IF NOT EXISTS idx_articles_discovered ON website_monitoring.articles(discovered_at DESC);
CREATE INDEX IF NOT EXISTS idx_articles_fulltext ON website_monitoring.articles(fulltext_fetched) WHERE NOT fulltext_fetched;
CREATE INDEX IF NOT EXISTS idx_articles_synced ON website_monitoring.articles(synced_to_weaviate) WHERE NOT synced_to_weaviate;
CREATE INDEX IF NOT EXISTS idx_articles_hash ON website_monitoring.articles(content_hash);
CREATE INDEX IF NOT EXISTS idx_articles_url ON website_monitoring.articles(url);
CREATE INDEX IF NOT EXISTS idx_articles_publication_date ON website_monitoring.articles(publication_date DESC);

COMMENT ON TABLE website_monitoring.articles IS 'Article metadata - fulltext stored in Weaviate';
COMMENT ON COLUMN website_monitoring.articles.content_hash IS 'SHA256 hash of URL for deduplication';
COMMENT ON COLUMN website_monitoring.articles.fetch_error IS 'Error message if fulltext fetch failed (NULL if successful)';

-- ============================================================================
-- Table: scrape_log
-- Logs scraping activity for monitoring and debugging
-- ============================================================================
CREATE TABLE IF NOT EXISTS website_monitoring.scrape_log (
    id BIGSERIAL PRIMARY KEY,
    website_id INT NOT NULL REFERENCES website_monitoring.websites(id) ON DELETE CASCADE,
    scraped_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    articles_found INT NOT NULL DEFAULT 0,
    articles_new INT NOT NULL DEFAULT 0,
    duration_seconds FLOAT,
    success BOOLEAN NOT NULL,
    error_message TEXT
);

CREATE INDEX IF NOT EXISTS idx_scrape_log_website ON website_monitoring.scrape_log(website_id);
CREATE INDEX IF NOT EXISTS idx_scrape_log_time ON website_monitoring.scrape_log(scraped_at DESC);

COMMENT ON TABLE website_monitoring.scrape_log IS 'Logs of scraping operations for monitoring';

-- ============================================================================
-- Views for convenience
-- ============================================================================

-- View: Recent articles with website info
CREATE OR REPLACE VIEW website_monitoring.recent_articles AS
SELECT
    a.id,
    a.title,
    a.url,
    a.publication_date,
    a.discovered_at,
    a.fulltext_fetched,
    a.synced_to_weaviate,
    w.name as website_name,
    w.type as website_type,
    w.priority
FROM website_monitoring.articles a
JOIN website_monitoring.websites w ON w.id = a.website_id
ORDER BY a.discovered_at DESC;

-- View: Articles pending fulltext fetch
CREATE OR REPLACE VIEW website_monitoring.pending_fulltext AS
SELECT
    a.id,
    a.title,
    a.url,
    a.discovered_at,
    a.fetch_attempts,
    a.fetch_error,
    w.name as website_name,
    w.url as website_url
FROM website_monitoring.articles a
JOIN website_monitoring.websites w ON w.id = a.website_id
WHERE NOT a.fulltext_fetched
  AND (a.fetch_attempts < 3 OR a.fetch_attempts IS NULL)
ORDER BY a.discovered_at DESC;

-- View: Articles pending Weaviate sync
CREATE OR REPLACE VIEW website_monitoring.pending_sync AS
SELECT
    a.id,
    a.title,
    a.url,
    a.fulltext_word_count,
    a.fulltext_fetched_at,
    w.name as website_name
FROM website_monitoring.articles a
JOIN website_monitoring.websites w ON w.id = a.website_id
WHERE a.fulltext_fetched = true
  AND a.synced_to_weaviate = false
ORDER BY a.fulltext_fetched_at DESC;

-- View: Scraping statistics by website
CREATE OR REPLACE VIEW website_monitoring.website_stats AS
SELECT
    w.id,
    w.name,
    w.type,
    w.enabled,
    w.last_scraped_at,
    COUNT(a.id) as total_articles,
    COUNT(a.id) FILTER (WHERE a.fulltext_fetched) as articles_with_fulltext,
    COUNT(a.id) FILTER (WHERE a.synced_to_weaviate) as articles_in_weaviate,
    COUNT(a.id) FILTER (WHERE a.fetch_error IS NOT NULL) as fetch_errors,
    MAX(a.discovered_at) as latest_article_date
FROM website_monitoring.websites w
LEFT JOIN website_monitoring.articles a ON a.website_id = w.id
GROUP BY w.id, w.name, w.type, w.enabled, w.last_scraped_at
ORDER BY w.priority DESC, w.name;

-- ============================================================================
-- Functions for common operations
-- ============================================================================

-- Function: Initialize websites from config
CREATE OR REPLACE FUNCTION website_monitoring.sync_websites_from_config(websites_json JSONB)
RETURNS TABLE (
    website_id INT,
    website_name TEXT,
    action TEXT
) AS $$
DECLARE
    website_rec RECORD;
    existing_id INT;
BEGIN
    FOR website_rec IN SELECT * FROM jsonb_array_elements(websites_json)
    LOOP
        SELECT id INTO existing_id
        FROM website_monitoring.websites
        WHERE url = (website_rec.value->>'url');

        IF existing_id IS NOT NULL THEN
            -- Update existing
            UPDATE website_monitoring.websites
            SET name = (website_rec.value->>'name'),
                type = (website_rec.value->>'type'),
                priority = COALESCE((website_rec.value->>'priority')::INT, priority),
                enabled = COALESCE((website_rec.value->>'enabled')::BOOLEAN, enabled),
                verify_ssl = COALESCE((website_rec.value->>'verify_ssl')::BOOLEAN, verify_ssl),
                selectors = website_rec.value->'selectors',
                updated_at = now()
            WHERE id = existing_id;

            RETURN QUERY SELECT existing_id, (website_rec.value->>'name')::TEXT, 'updated'::TEXT;
        ELSE
            -- Insert new
            INSERT INTO website_monitoring.websites (name, url, type, priority, enabled, verify_ssl, selectors)
            VALUES (
                (website_rec.value->>'name'),
                (website_rec.value->>'url'),
                (website_rec.value->>'type'),
                COALESCE((website_rec.value->>'priority')::INT, 5),
                COALESCE((website_rec.value->>'enabled')::BOOLEAN, true),
                COALESCE((website_rec.value->>'verify_ssl')::BOOLEAN, true),
                website_rec.value->'selectors'
            )
            RETURNING id, name, 'created'::TEXT INTO website_id, website_name, action;

            RETURN NEXT;
        END IF;
    END LOOP;
END;
$$ LANGUAGE plpgsql;

COMMENT ON FUNCTION website_monitoring.sync_websites_from_config IS 'Sync websites table from JSON config file';