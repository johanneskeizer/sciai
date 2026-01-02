#!/usr/bin/env python3
"""
Quick diagnostic script to check Weaviate and PostgreSQL counts
"""
import sys
from pathlib import Path


print("Checking Website Monitoring Data...")
print("=" * 60)

# Check PostgreSQL
print("\n### POSTGRESQL ###\n")
try:
    from store import db as dbh

    with dbh.connect() as conn:
        with conn.cursor() as cur:
            # Check old schema
            cur.execute("""
                SELECT EXISTS (
                    SELECT FROM information_schema.tables
                    WHERE table_schema = 'pd_monitoring'
                    AND table_name = 'website_content'
                )
            """)
            old_exists = cur.fetchone()[0]

            if old_exists:
                cur.execute('SELECT COUNT(*) FROM pd_monitoring.website_content')
                old_count = cur.fetchone()[0]
                print(f"✓ OLD schema (pd_monitoring.website_content): {old_count:,} articles")
            else:
                print("✗ OLD schema does not exist")

            # Check new schema
            cur.execute("""
                SELECT EXISTS (
                    SELECT FROM information_schema.tables
                    WHERE table_schema = 'website_monitoring'
                    AND table_name = 'articles'
                )
            """)
            new_exists = cur.fetchone()[0]

            if new_exists:
                cur.execute('SELECT COUNT(*) FROM website_monitoring.articles')
                total = cur.fetchone()[0]

                cur.execute('SELECT COUNT(*) FROM website_monitoring.articles WHERE fulltext_fetched = true')
                fetched = cur.fetchone()[0]

                cur.execute('SELECT COUNT(*) FROM website_monitoring.articles WHERE synced_to_weaviate = true')
                synced = cur.fetchone()[0]

                print(f"✓ NEW schema (website_monitoring.articles): {total:,} articles")
                print(f"    - Fulltext fetched: {fetched:,}")
                print(f"    - Synced to Weaviate: {synced:,}")
            else:
                print("✗ NEW schema does not exist")

except Exception as e:
    print(f"✗ PostgreSQL error: {e}")

# Check Weaviate
print("\n### WEAVIATE ###\n")
try:
    import weaviate

    client = weaviate.connect_to_local()
    try:
        # Check old collection
        if client.collections.exists('ClSciAI_PDMonitoring'):
            old_coll = client.collections.get('ClSciAI_PDMonitoring')
            old_agg = old_coll.aggregate.over_all(total_count=True)
            print(f"✓ OLD collection (ClSciAI_PDMonitoring): {old_agg.total_count:,} vectors")
        else:
            print("✗ OLD collection does not exist")

        # Check new collection
        if client.collections.exists('ClSciAI_WebsiteContent'):
            new_coll = client.collections.get('ClSciAI_WebsiteContent')
            new_agg = new_coll.aggregate.over_all(total_count=True)
            print(f"✓ NEW collection (ClSciAI_WebsiteContent): {new_agg.total_count:,} vectors")
        else:
            print("✗ NEW collection does not exist")

    finally:
        client.close()

except Exception as e:
    print(f"✗ Weaviate error: {e}")

print("\n" + "=" * 60)
print("Diagnosis complete\n")
