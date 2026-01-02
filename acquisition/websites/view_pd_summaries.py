#!/usr/bin/env python3
"""
view_pd_summaries.py
View the generated PD monthly summaries.
"""
from _infra.config import load_settings
import os
import psycopg
from dotenv import load_dotenv, find_dotenv
from pathlib import Path

settings = load_settings()
def load_env():
    found = find_dotenv(filename=".env", usecwd=True)
    if found:
        load_dotenv(found, override=False)
    
    if not os.getenv("PG_DSN"):
        proj = Path(__file__).resolve().parents[1]
        alt = proj / ".env"
        if alt.exists():
            load_dotenv(alt, override=False)
    
    if not os.getenv("PG_DSN"):
        raise RuntimeError("PG_DSN not set")

load_env()
PG_DSN = os.getenv("PG_DSN")

def view_summaries():
    with psycopg.connect(PG_DSN) as conn, conn.cursor() as cur:
        # Get all summaries
        cur.execute("""
            SELECT summary_month, summary_text, key_findings, website_count, content_count, generated_at
            FROM pd_monitoring.monthly_summaries 
            ORDER BY summary_month DESC
        """)
        
        summaries = cur.fetchall()
        
        if not summaries:
            print("No monthly summaries found in the database.")
            return
        
        print("=" * 80)
        print("PARKINSON'S DISEASE MONTHLY SUMMARIES")
        print("=" * 80)
        
        for summary_month, summary_text, key_findings, website_count, content_count, generated_at in summaries:
            print(f"\n📅 MONTH: {summary_month.strftime('%B %Y')}")
            print(f"📊 Websites: {website_count}, Articles: {content_count}")
            print(f"🕒 Generated: {generated_at.strftime('%Y-%m-%d %H:%M')}")
            print("-" * 80)
            print(summary_text)
            print("\n🔑 KEY FINDINGS:")
            if key_findings:
                for i, finding in enumerate(key_findings, 1):
                    print(f"  {i}. {finding}")
            else:
                print("  No key findings extracted")
            print("=" * 80)

def view_recent_articles():
    """View recently scraped articles"""
    with psycopg.connect(PG_DSN) as conn, conn.cursor() as cur:
        cur.execute("""
            SELECT website_name, title, content_type, publication_date, scraped_at
            FROM pd_monitoring.website_content 
            ORDER BY scraped_at DESC 
            LIMIT 20
        """)
        
        articles = cur.fetchall()
        
        print("\n" + "=" * 80)
        print("RECENTLY SCRAPED ARTICLES")
        print("=" * 80)
        
        for website, title, content_type, pub_date, scraped_at in articles:
            print(f"\n🌐 {website} ({content_type})")
            print(f"📖 {title}")
            if pub_date:
                print(f"📅 Published: {pub_date}")
            print(f"🕒 Scraped: {scraped_at.strftime('%Y-%m-%d %H:%M')}")
            print("-" * 80)

if __name__ == "__main__":
    view_summaries()
    view_recent_articles()
