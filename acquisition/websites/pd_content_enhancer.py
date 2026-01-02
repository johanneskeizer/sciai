#!/usr/bin/env python3
"""
pd_content_enhancer.py - FIXED VERSION
Fetches full text content from article URLs and generates summaries.
"""
from _infra.config import load_settings
import os
import re
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any, Optional
from urllib.parse import urljoin, urlparse
import requests
from bs4 import BeautifulSoup
import psycopg
from psycopg.rows import dict_row  # ADD THIS IMPORT
from dotenv import load_dotenv, find_dotenv
import time
import hashlib

# ---------- Environment Setup ----------

settings = load_settings()
def load_env():
    found = find_dotenv(filename=".env", usecwd=True)
    if found:
        load_dotenv(found, override=False)

    if not os.getenv("PG_DSN_SCIAI") and not os.getenv("PG_DSN"):
        # Try infrastructure/.env
        proj = Path(__file__).resolve().parents[3]  # Go up to repo root
        alt = proj / "infrastructure/.env"
        if alt.exists():
            load_dotenv(alt, override=False)

    # Prefer PG_DSN_SCIAI, fall back to PG_DSN
    dsn = os.getenv("PG_DSN_SCIAI") or os.getenv("PG_DSN")
    if not dsn:
        raise RuntimeError("PG_DSN_SCIAI or PG_DSN not set")
    return dsn

load_env()
PG_DSN = os.getenv("PG_DSN_SCIAI") or os.getenv("PG_DSN")

# ---------- Database Schema Enhancement ----------
DDL_CONTENT_ENHANCEMENT = """
-- Table for enhanced article content
CREATE TABLE IF NOT EXISTS pd_monitoring.article_details (
    id BIGSERIAL PRIMARY KEY,
    content_hash TEXT NOT NULL REFERENCES pd_monitoring.website_content(content_hash),
    full_content TEXT,
    summary TEXT,
    key_points JSONB,
    word_count INT,
    reading_time_minutes INT,
    topics JSONB,
    fetched_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE(content_hash)
);

CREATE INDEX IF NOT EXISTS idx_article_details_hash ON pd_monitoring.article_details(content_hash);
"""

# ---------- Content Fetcher ----------
class ArticleContentFetcher:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,image/apng,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        })
    
    def fetch_article_content(self, url: str, title: str) -> Dict[str, Any]:
        """Fetch full article content from URL"""
        try:
            response = self.session.get(url, timeout=30, allow_redirects=True)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove unwanted elements
            for element in soup.find_all(['script', 'style', 'nav', 'header', 'footer', 'aside']):
                element.decompose()
            
            # Try multiple content extraction strategies
            content = self.extract_content(soup, url)
            
            if not content or len(content.strip()) < 100:
                return {
                    'success': False,
                    'error': 'No substantial content found',
                    'full_content': None,
                    'word_count': 0,
                    'reading_time': 0
                }
            
            # Clean and process content
            cleaned_content = self.clean_content(content)
            word_count = len(cleaned_content.split())
            reading_time = max(1, word_count // 200)  # Assume 200 wpm reading speed
            
            return {
                'success': True,
                'full_content': cleaned_content,
                'word_count': word_count,
                'reading_time_minutes': reading_time,
                'url': url
            }
            
        except Exception as e:
            logging.error(f"Failed to fetch content from {url}: {e}")
            return {
                'success': False,
                'error': str(e),
                'full_content': None,
                'word_count': 0,
                'reading_time': 0
            }
    
    def extract_content(self, soup: BeautifulSoup, url: str) -> str:
        """Extract main content using multiple strategies"""
        content_selectors = [
            # Common article content selectors
            "article .content",
            "article .entry-content",
            "article .post-content",
            "article .article-content",
            ".article-body",
            ".post-body",
            ".entry-body",
            "[class*='content']",
            "[class*='body']",
            # Fallback to article tag
            "article",
            # Generic content areas
            ".main-content",
            ".content-area",
            "#content",
            "#main"
        ]
        
        # Try specific selectors first
        for selector in content_selectors:
            elements = soup.select(selector)
            if elements:
                # Get the largest content block
                elements.sort(key=lambda x: len(x.get_text()), reverse=True)
                content = elements[0].get_text()
                if len(content.strip()) > 200:
                    return content
        
        # Fallback: get all paragraphs and combine
        paragraphs = soup.find_all('p')
        if paragraphs:
            content = ' '.join([p.get_text() for p in paragraphs])
            if len(content.strip()) > 200:
                return content
        
        return ""
    
    def clean_content(self, content: str) -> str:
        """Clean and normalize content"""
        # Remove extra whitespace
        content = re.sub(r'\s+', ' ', content)
        
        # Remove common unwanted patterns
        unwanted_patterns = [
            r'Share on\w+',
            r'Follow us on\w+',
            r'Subscribe.*newsletter',
            r'Read more.*',
            r'Continue reading.*',
            r'Advertisement',
            r'Related:.*',
            r'Click here.*',
        ]
        
        for pattern in unwanted_patterns:
            content = re.sub(pattern, '', content, flags=re.IGNORECASE)
        
        return content.strip()

# ---------- Content Summarizer ----------
class ContentSummarizer:
    def __init__(self):
        self.deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
    
    def generate_summary(self, content: str, title: str, source: str) -> Dict[str, Any]:
        """Generate summary and key points from content"""
        if not content or len(content) < 100:
            return {
                'summary': "Content too short for meaningful summary",
                'key_points': [],
                'topics': []
            }
        
        if self.deepseek_api_key:
            return self.generate_ai_summary(content, title, source)
        else:
            return self.generate_basic_summary(content)
    
    def generate_ai_summary(self, content: str, title: str, source: str) -> Dict[str, Any]:
        """Generate summary using DeepSeek AI"""
        try:
            # Truncate content if too long (keep first 4000 words)
            words = content.split()
            if len(words) > 4000:
                content = ' '.join(words[:4000]) + "... [content truncated]"
            
            prompt = f"""
            Please analyze this Parkinson's Disease related article and provide:

            ARTICLE TITLE: {title}
            SOURCE: {source}

            CONTENT:
            {content}

            Please provide:
            1. A comprehensive summary (2-3 paragraphs)
            2. 3-5 key bullet points of the most important information
            3. Main topics/themes covered

            Focus on:
            - New research findings
            - Treatment developments  
            - Patient resources
            - Clinical trial information
            - Important dates or timelines
            - Any novel approaches or breakthroughs

            Structure your response as JSON:
            {{
                "summary": "detailed summary here",
                "key_points": ["point 1", "point 2", ...],
                "topics": ["topic1", "topic2", ...]
            }}
            """
            
            headers = {
                "Authorization": f"Bearer {self.deepseek_api_key}",
                "Content-Type": "application/json"
            }
            
            data = {
                "model": "deepseek-chat",
                "messages": [
                    {"role": "system", "content": "You are a medical research analyst specializing in Parkinson's Disease. Provide accurate, comprehensive summaries of PD-related content."},
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.3,
                "max_tokens": 1500
            }
            
            response = requests.post(
                "https://api.deepseek.com/chat/completions",
                headers=headers,
                json=data,
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                response_text = result['choices'][0]['message']['content']
                
                # Try to parse JSON response
                try:
                    # Extract JSON from response if it's wrapped in text
                    json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
                    if json_match:
                        summary_data = json.loads(json_match.group())
                    else:
                        summary_data = self.parse_text_response(response_text)
                    
                    return summary_data
                    
                except json.JSONDecodeError:
                    return self.parse_text_response(response_text)
            else:
                logging.error(f"DeepSeek API error: {response.status_code}")
                return self.generate_basic_summary(content)
                
        except Exception as e:
            logging.error(f"AI summary generation failed: {e}")
            return self.generate_basic_summary(content)
    
    def parse_text_response(self, text: str) -> Dict[str, Any]:
        """Parse text response into structured data"""
        # Simple parsing logic for text responses
        lines = text.split('\n')
        summary = []
        key_points = []
        topics = []
        
        current_section = None
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            if 'summary' in line.lower() or 'summary:' in line:
                current_section = 'summary'
            elif 'key point' in line.lower() or 'bullet' in line.lower():
                current_section = 'key_points'
            elif 'topic' in line.lower():
                current_section = 'topics'
            elif line.startswith('- ') or line.startswith('• '):
                if current_section == 'key_points':
                    key_points.append(line[2:])
                elif current_section == 'topics':
                    topics.append(line[2:])
            elif current_section == 'summary':
                summary.append(line)
        
        return {
            'summary': ' '.join(summary) if summary else "No summary generated",
            'key_points': key_points if key_points else ["No key points extracted"],
            'topics': topics if topics else ["General Parkinson's Disease"]
        }
    
    def generate_basic_summary(self, content: str) -> Dict[str, Any]:
        """Generate basic summary without AI"""
        sentences = content.split('. ')
        if len(sentences) > 5:
            summary = '. '.join(sentences[:3]) + '.'
        else:
            summary = content[:500] + '...' if len(content) > 500 else content
        
        # Extract potential key points (sentences with important keywords)
        important_keywords = ['study', 'research', 'treatment', 'therapy', 'clinical', 'trial', 
                             'finding', 'discovery', 'breakthrough', 'new', 'improved', 'effective']
        
        key_points = []
        for sentence in sentences[:10]:  # Check first 10 sentences
            if any(keyword in sentence.lower() for keyword in important_keywords):
                if len(sentence) > 20 and len(sentence) < 200:
                    key_points.append(sentence)
                    if len(key_points) >= 3:
                        break
        
        if not key_points:
            key_points = [sentences[0] if sentences else "Important information about Parkinson's Disease"]
        
        return {
            'summary': summary,
            'key_points': key_points[:3],
            'topics': ["Parkinson's Disease Research", "Medical Information"]
        }

# ---------- Main Enhancer Class - FIXED ----------
class PDContentEnhancer:
    def __init__(self, dsn: str):
        self.dsn = dsn
        self.fetcher = ArticleContentFetcher()
        self.summarizer = ContentSummarizer()
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger("PDContentEnhancer")
    
    def ensure_schema(self, cur):
        """Ensure enhancement schema exists"""
        cur.execute(DDL_CONTENT_ENHANCEMENT)
    
    def get_articles_needing_enhancement(self, cur, limit: int = 20) -> List[Dict]:
        """Get articles that need content enhancement"""
        cur.execute("""
            SELECT wc.content_hash, wc.title, wc.full_url, wc.website_name, wc.content_text
            FROM pd_monitoring.website_content wc
            LEFT JOIN pd_monitoring.article_details ad ON wc.content_hash = ad.content_hash
            WHERE ad.content_hash IS NULL
            AND wc.full_url IS NOT NULL
            AND wc.full_url != wc.website_url
            ORDER BY wc.priority DESC, wc.scraped_at DESC
            LIMIT %s
        """, (limit,))
        
        return cur.fetchall()
    
    def enhance_article(self, article: Dict) -> Dict[str, Any]:
        """Fetch full content and generate summary for an article"""
        self.logger.info(f"Enhancing: {article['title'][:60]}...")
        
        # Fetch full content
        content_result = self.fetcher.fetch_article_content(
            article['full_url'], 
            article['title']
        )
        
        if not content_result['success']:
            self.logger.warning(f"Failed to fetch content: {content_result['error']}")
            # Use existing snippet as fallback
            content_to_summarize = article['content_text']
            word_count = len(content_to_summarize.split())
            reading_time = max(1, word_count // 200)
        else:
            content_to_summarize = content_result['full_content']
            word_count = content_result['word_count']
            reading_time = content_result['reading_time_minutes']
        
        # Generate summary
        summary_result = self.summarizer.generate_summary(
            content_to_summarize,
            article['title'],
            article['website_name']
        )
        
        return {
            'content_hash': article['content_hash'],
            'full_content': content_to_summarize,
            'summary': summary_result['summary'],
            'key_points': summary_result['key_points'],
            'topics': summary_result['topics'],
            'word_count': word_count,
            'reading_time_minutes': reading_time
        }
    
    def store_enhanced_content(self, cur, enhanced_article: Dict):
        """Store enhanced article content"""
        cur.execute("""
            INSERT INTO pd_monitoring.article_details 
            (content_hash, full_content, summary, key_points, topics, word_count, reading_time_minutes)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (content_hash) DO UPDATE SET
                full_content = EXCLUDED.full_content,
                summary = EXCLUDED.summary,
                key_points = EXCLUDED.key_points,
                topics = EXCLUDED.topics,
                word_count = EXCLUDED.word_count,
                reading_time_minutes = EXCLUDED.reading_time_minutes,
                fetched_at = NOW()
        """, (
            enhanced_article['content_hash'],
            enhanced_article['full_content'],
            enhanced_article['summary'],
            json.dumps(enhanced_article['key_points']),
            json.dumps(enhanced_article['topics']),
            enhanced_article['word_count'],
            enhanced_article['reading_time_minutes']
        ))
    
    def run(self, limit: int = 10) -> Dict[str, Any]:
        """Main enhancement execution - FIXED cursor handling"""
        try:
            with psycopg.connect(self.dsn) as conn:
                # Use dict_row cursor factory to get dictionaries instead of tuples
                with conn.cursor(row_factory=dict_row) as cur:
                    self.ensure_schema(cur)
                    
                    # Get articles needing enhancement
                    articles = self.get_articles_needing_enhancement(cur, limit)
                    self.logger.info(f"Found {len(articles)} articles to enhance")
                    
                    enhanced_count = 0
                    for article in articles:
                        try:
                            # Enhance article
                            enhanced = self.enhance_article(article)
                            
                            # Store enhanced content
                            self.store_enhanced_content(cur, enhanced)
                            enhanced_count += 1
                            
                            self.logger.info(f"✓ Enhanced: {article['title'][:50]}... "
                                           f"({enhanced['word_count']} words, {enhanced['reading_time_minutes']} min)")
                            
                            # Be respectful to servers
                            time.sleep(2)
                            
                        except Exception as e:
                            self.logger.error(f"Failed to enhance article {article['title'][:50]}: {e}")
                            continue
                    
                    conn.commit()
                    
                    return {
                        'status': 'success',
                        'articles_enhanced': enhanced_count,
                        'total_processed': len(articles)
                    }
                
        except Exception as e:
            self.logger.error(f"Content enhancement failed: {e}")
            return {
                'status': 'error',
                'error': str(e)
            }

# ---------- Enhanced Viewer - FIXED ----------
def view_enhanced_articles():
    """View articles with enhanced content and summaries"""
    with psycopg.connect(PG_DSN) as conn:
        with conn.cursor(row_factory=dict_row) as cur:  # FIXED: Use dict_row
            cur.execute("""
                SELECT 
                    wc.website_name,
                    wc.title,
                    wc.full_url,
                    wc.content_type,
                    ad.summary,
                    ad.key_points,
                    ad.topics,
                    ad.word_count,
                    ad.reading_time_minutes,
                    ad.fetched_at
                FROM pd_monitoring.website_content wc
                JOIN pd_monitoring.article_details ad ON wc.content_hash = ad.content_hash
                ORDER BY ad.fetched_at DESC
                LIMIT 20
            """)
            
            articles = cur.fetchall()
            
            if not articles:
                print("No enhanced articles found. Run the enhancer first.")
                return
            
            print("=" * 100)
            print("ENHANCED PARKINSON'S DISEASE ARTICLES")
            print("=" * 100)
            
            for article in articles:
                print(f"\n🎯 {article['website_name']} | {article['content_type'].upper()}")
                print(f"📖 {article['title']}")
                print(f"🔗 {article['full_url']}")
                print(f"📊 {article['word_count']} words | ⏱️ {article['reading_time_minutes']} min read")
                print(f"🕒 Enhanced: {article['fetched_at'].strftime('%Y-%m-%d %H:%M')}")
                print("-" * 100)
                
                print("📋 SUMMARY:")
                print(article['summary'])
                print()
                
                print("🔑 KEY POINTS:")
                if article['key_points']:
                    for i, point in enumerate(article['key_points'], 1):
                        print(f"  {i}. {point}")
                else:
                    print("  No key points available")
                print()
                
                print("🏷️ TOPICS:")
                if article['topics']:
                    print("  " + ", ".join(article['topics']))
                else:
                    print("  No topics identified")
                
                print("=" * 100)

# ---------- Main Execution ----------
def main():
    """Main entry point"""
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "view":
        view_enhanced_articles()
        return
    
    try:
        enhancer = PDContentEnhancer(PG_DSN)
        limit = int(sys.argv[1]) if len(sys.argv) > 1 else 10
        results = enhancer.run(limit)
        
        if results['status'] == 'success':
            print(f"ENHANCEMENT_COMPLETED enhanced={results['articles_enhanced']} "
                  f"processed={results['total_processed']}")
            
            # Show enhanced articles
            if results['articles_enhanced'] > 0:
                print("\nEnhanced articles are ready! Run: python pd_content_enhancer.py view")
        else:
            print(f"ENHANCEMENT_FAILED error={results['error']}")
            
    except Exception as e:
        logging.error(f"Content enhancement failed: {e}")
        print(f"ENHANCEMENT_FAILED error={str(e)}")

if __name__ == "__main__":
    main()
