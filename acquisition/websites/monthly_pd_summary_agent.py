#!/usr/bin/env python3
"""
monthly_pd_summary_agent.py - FINAL VERSION
With DeepSeek support and improved scraping strategy.
"""
from _infra.config import load_settings
import os
import re
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import requests
from bs4 import BeautifulSoup
import psycopg
from dotenv import load_dotenv, find_dotenv
from urllib.parse import urljoin, urlparse
import time
import ssl
import urllib3

# Disable SSL warnings for problematic sites

settings = load_settings()
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ---------- Configuration ----------
@dataclass
class PDWebsite:
    name: str
    url: str
    type: str  # research, news, foundation, clinical_trials
    selectors: Dict[str, str]  # CSS selectors for content
    priority: int
    verify_ssl: bool = True
    requires_javascript: bool = False  # Sites that need browser automation

class PDSummaryConfig:
    def __init__(self):
        self.batch_size = int(os.getenv("PD_BATCH_SIZE", "50"))
        self.request_timeout = int(os.getenv("PD_TIMEOUT", "30"))
        self.max_workers = int(os.getenv("PD_MAX_WORKERS", "3"))
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        self.deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
        self.summary_model = os.getenv("PD_SUMMARY_MODEL", "deepseek-chat")

# ---------- Environment Setup ----------
def load_env():
    """Load environment variables"""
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

# ---------- PD Websites Configuration - OPTIMIZED ----------
PD_WEBSITES = [
    # Foundation sites that work well
    PDWebsite(
        name="Michael J. Fox Foundation",
        url="https://www.michaeljfox.org/news",
        type="foundation",
        selectors={
            "articles": ".news-item, .article, .post, .card",
            "title": "h2, h3, h4, .title, .entry-title",
            "date": ".date, time, .post-date, .news-date",
            "content": ".excerpt, .summary, .entry-content, p",
            "link": "a"
        },
        priority=10
    ),
    PDWebsite(
        name="Parkinson's Foundation",
        url="https://www.parkinson.org/blog",
        type="foundation",
        selectors={
            "articles": ".blog-post, article, .post, .card",
            "title": "h1, h2, h3, .post-title, .entry-title",
            "date": ".post-date, time, .date, .entry-date",
            "content": ".post-content, .entry-content, .excerpt, p",
            "link": "a"
        },
        priority=10
    ),
    PDWebsite(
        name="American Parkinson Disease Association",
        url="https://www.apdaparkinson.org/news/",
        type="foundation",
        selectors={
            "articles": ".news-item, article, .post, .card",
            "title": "h2, h3, .title, .entry-title",
            "date": ".date, time, .post-date",
            "content": ".excerpt, .summary, p",
            "link": "a"
        },
        priority=9
    ),
    PDWebsite(
        name="Parkinson's UK",
        url="https://www.parkinsons.org.uk/news",
        type="foundation",
        selectors={
            "articles": ".news-item, article, .card, .teaser",
            "title": "h2, h3, .title, .teaser__title",
            "date": ".date, time, .teaser__date",
            "content": ".summary, .excerpt, .teaser__content, p",
            "link": "a"
        },
        priority=8
    ),
    # RSS feeds that work reliably
    PDWebsite(
        name="PubMed PD Latest",
        url="https://pubmed.ncbi.nlm.nih.gov/rss/search/1tP3O_8vLU3YL4PTzPhB6Syl2V7bR5cH/?limit=15",
        type="research",
        selectors={
            "articles": "item",
            "title": "title",
            "date": "pubdate, date",
            "content": "description",
            "link": "link"
        },
        priority=9
    ),
    PDWebsite(
        name="ClinicalTrials.gov PD",
        url="https://clinicaltrials.gov/ct2/results/rss.xml?cond=Parkinson+Disease&count=20",
        type="clinical_trials",
        selectors={
            "articles": "item",
            "title": "title",
            "date": "pubdate, date",
            "content": "description",
            "link": "link"
        },
        priority=8
    ),
    # News sites with better selectors
    PDWebsite(
        name="Medical News Today - PD",
        url="https://www.medicalnewstoday.com/parkinsons-disease",
        type="news",
        selectors={
            "articles": ".article-summary, .card, .post-preview, article",
            "title": "h2, h3, .title, .article-title",
            "date": ".date, time, .article-date",
            "content": ".summary, .excerpt, p",
            "link": "a"
        },
        priority=7
    ),
    PDWebsite(
        name="Science Daily PD News",
        url="https://www.sciencedaily.com/news/mind_brain/parkinson's_disease/",
        type="news",
        selectors={
            "articles": ".latest-head, .story, .news-item, .latest-research",
            "title": "h3, .headline, .title",
            "date": ".date, time",
            "content": ".summary, p",
            "link": "a"
        },
        priority=7
    ),
    # Additional reliable sources
    PDWebsite(
        name="Davis Phinney Foundation",
        url="https://www.davisphinneyfoundation.org/blog/",
        type="foundation",
        selectors={
            "articles": ".post, article, .blog-item, .entry",
            "title": "h2, .title, .entry-title",
            "date": ".date, time, .post-date",
            "content": ".excerpt, .entry-content, p",
            "link": "a"
        },
        priority=7,
        verify_ssl=True
    ),
    PDWebsite(
        name="Healthline PD Articles",
        url="https://www.healthline.com/health/parkinsons-disease",
        type="news",
        selectors={
            "articles": ".article, .post, .card, .css-1a6c0qt",
            "title": "h2, h3, .title, .css-1a6c0qt",
            "date": ".date, time",
            "content": ".excerpt, .summary, p",
            "link": "a"
        },
        priority=6
    ),
    PDWebsite(
        name="NIH NINDS PD Updates",
        url="https://www.ninds.nih.gov/current-research/focus-disorders/focus-parkinsons-disease-research",
        type="research",
        selectors={
            "articles": ".news-item, .update, .announcement, article",
            "title": "h2, h3, .title",
            "date": ".date, time",
            "content": ".content, .summary, p",
            "link": "a"
        },
        priority=8
    ),
    PDWebsite(
        name="Everyday Health PD",
        url="https://www.everydayhealth.com/parkinsons-disease/",
        type="news",
        selectors={
            "articles": ".article, .post, .card, .content-item",
            "title": "h2, h3, .title",
            "date": ".date, time",
            "content": ".excerpt, .summary, p",
            "link": "a"
        },
        priority=6
    )
]

# ---------- Database Schema ----------
DDL_PD_MONITORING = """
CREATE SCHEMA IF NOT EXISTS pd_monitoring;

CREATE TABLE IF NOT EXISTS pd_monitoring.website_content (
    id BIGSERIAL PRIMARY KEY,
    website_name TEXT NOT NULL,
    website_url TEXT NOT NULL,
    content_type TEXT NOT NULL,
    title TEXT,
    content_text TEXT,
    full_url TEXT,
    publication_date DATE,
    scraped_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    content_hash TEXT NOT NULL,
    priority INT NOT NULL DEFAULT 5,
    UNIQUE(content_hash)
);

CREATE TABLE IF NOT EXISTS pd_monitoring.monthly_summaries (
    id BIGSERIAL PRIMARY KEY,
    summary_month DATE NOT NULL,
    summary_text TEXT NOT NULL,
    key_findings JSONB,
    website_count INT NOT NULL,
    content_count INT NOT NULL,
    generated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE(summary_month)
);

CREATE INDEX IF NOT EXISTS idx_website_content_date ON pd_monitoring.website_content(publication_date);
CREATE INDEX IF NOT EXISTS idx_website_content_hash ON pd_monitoring.website_content(content_hash);
CREATE INDEX IF NOT EXISTS idx_website_content_website ON pd_monitoring.website_content(website_name);
"""

# ---------- Content Scraper - IMPROVED ----------
class PDContentScraper:
    def __init__(self, config: PDSummaryConfig):
        self.config = config
        self.session = requests.Session()
        
        # More realistic headers to avoid blocking
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,image/apng,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Accept-Encoding": "gzip, deflate, br",
            "Connection": "keep-alive",
            "Upgrade-Insecure-Requests": "1",
            "Sec-Fetch-Dest": "document",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-Site": "none",
            "Cache-Control": "max-age=0",
        })
        
    def scrape_website(self, website: PDWebsite) -> List[Dict[str, Any]]:
        """Scrape content from a PD website with improved strategy"""
        try:
            response = self.session.get(
                website.url, 
                timeout=self.config.request_timeout,
                verify=website.verify_ssl,
                headers={'User-Agent': self.session.headers['User-Agent']}
            )
            response.raise_for_status()
            
            # Check if it's RSS/XML
            if self.is_rss_content(response):
                return self.parse_rss_feed(response.content, website)
            else:
                return self.parse_html_content(response.content, website)
            
        except requests.exceptions.SSLError as e:
            logging.warning(f"SSL error for {website.name}, trying without verification: {e}")
            try:
                response = self.session.get(website.url, timeout=self.config.request_timeout, verify=False)
                response.raise_for_status()
                return self.parse_html_content(response.content, website)
            except Exception as e2:
                logging.error(f"Failed to scrape {website.name} even without SSL: {e2}")
                return []
        except Exception as e:
            logging.error(f"Failed to scrape {website.name}: {e}")
            return []
    
    def is_rss_content(self, response) -> bool:
        """Check if content is RSS/XML"""
        content_type = response.headers.get('content-type', '').lower()
        return ('xml' in content_type or 
                response.url.endswith('.xml') or 
                response.url.endswith('/rss') or
                'rss' in response.url)
    
    def parse_rss_feed(self, content: bytes, website: PDWebsite) -> List[Dict[str, Any]]:
        """Parse RSS/XML feeds"""
        try:
            soup = BeautifulSoup(content, 'xml')
            articles = []
            
            items = soup.find_all('item')[:15]  # Limit to first 15 items
            
            for item in items:
                try:
                    title_elem = item.find('title')
                    title = title_elem.get_text().strip() if title_elem else None
                    
                    description_elem = item.find('description')
                    content_text = description_elem.get_text().strip() if description_elem else None
                    
                    link_elem = item.find('link')
                    link = link_elem.get_text().strip() if link_elem else website.url
                    
                    date_elem = item.find('pubDate') or item.find('date')
                    date_text = date_elem.get_text().strip() if date_elem else None
                    publication_date = self.parse_date(date_text)
                    
                    if title and content_text:
                        # Clean up content
                        content_text = self.clean_content(content_text)
                        
                        articles.append({
                            'website_name': website.name,
                            'website_url': website.url,
                            'content_type': website.type,
                            'title': title,
                            'content_text': content_text[:1000],  # Limit length
                            'full_url': link,
                            'publication_date': publication_date,
                            'content_hash': self.generate_hash(title + content_text),
                            'priority': website.priority
                        })
                except Exception as e:
                    logging.debug(f"Failed to parse RSS item from {website.name}: {e}")
                    continue
                    
            return articles
            
        except Exception as e:
            logging.error(f"Failed to parse RSS feed from {website.name}: {e}")
            return []
    
    def parse_html_content(self, content: bytes, website: PDWebsite) -> List[Dict[str, Any]]:
        """Parse HTML content with multiple strategies"""
        try:
            soup = BeautifulSoup(content, 'html.parser')
            articles = []
            
            # Try multiple selector patterns in order
            article_selectors = [
                website.selectors["articles"],
                "article",
                ".post", 
                ".news-item",
                ".card",
                ".story",
                ".teaser",
                ".content-item",
                "[class*='article']",
                "[class*='news']",
                "[class*='post']"
            ]
            
            article_elements = []
            for selector in article_selectors:
                try:
                    elements = soup.select(selector)
                    if elements:
                        article_elements = elements
                        logging.debug(f"Found {len(elements)} elements with selector: {selector}")
                        break
                except Exception as e:
                    continue
            
            if not article_elements:
                # Fallback: look for any elements that might contain articles
                potential_elements = soup.find_all(['div', 'section'], class_=re.compile(r'(article|post|news|card|teaser)'))
                article_elements = potential_elements
            
            for element in article_elements[:15]:  # Limit to first 15 articles
                try:
                    article_data = self.extract_article_data(element, website)
                    if article_data and self.is_recent(article_data.get('publication_date')):
                        articles.append(article_data)
                except Exception as e:
                    logging.debug(f"Failed to extract article from {website.name}: {e}")
                    continue
                    
            return articles
            
        except Exception as e:
            logging.error(f"Failed to parse HTML from {website.name}: {e}")
            return []
    
    def extract_article_data(self, element, website: PDWebsite) -> Optional[Dict[str, Any]]:
        """Extract data from an article element with multiple fallbacks"""
        # Extract title with multiple selector attempts
        title = None
        title_selectors = [
            website.selectors["title"],
            "h1", "h2", "h3", "h4",
            ".title", ".entry-title", ".post-title", 
            ".headline", ".article-title",
            "[class*='title']"
        ]
        
        for selector in title_selectors:
            try:
                title_element = element.select_one(selector)
                if title_element and title_element.get_text().strip():
                    title = title_element.get_text().strip()
                    break
            except:
                continue
        
        # Extract content with multiple selector attempts
        content = None
        content_selectors = [
            website.selectors["content"],
            ".excerpt", ".summary", ".entry-content",
            ".post-content", ".article-content",
            ".teaser-content", ".content",
            "p", "[class*='content']", "[class*='excerpt']"
        ]
        
        for selector in content_selectors:
            try:
                content_element = element.select_one(selector)
                if content_element and content_element.get_text().strip():
                    content = content_element.get_text().strip()
                    # Get first 3 paragraphs if it's a content container
                    if selector in [".entry-content", ".post-content", ".article-content"]:
                        paragraphs = content_element.find_all('p')[:3]
                        if paragraphs:
                            content = ' '.join([p.get_text().strip() for p in paragraphs])
                    break
            except:
                continue
        
        # Extract date
        date_element = None
        date_selectors = [
            website.selectors["date"],
            ".date", "time", ".post-date", 
            ".entry-date", ".publish-date",
            "[class*='date']", "[datetime]"
        ]
        
        for selector in date_selectors:
            try:
                date_element = element.select_one(selector)
                if date_element:
                    break
            except:
                continue
        
        date_text = date_element.get_text().strip() if date_element else None
        if date_element and date_element.get('datetime'):
            date_text = date_element.get('datetime')
        publication_date = self.parse_date(date_text)
        
        # Extract link
        link = website.url
        link_selectors = [
            website.selectors["link"],
            "a", ".read-more", "[href]"
        ]
        
        for selector in link_selectors:
            try:
                link_element = element.select_one(selector)
                if link_element and link_element.get('href'):
                    href = link_element.get('href')
                    if href and not href.startswith('javascript:'):
                        link = urljoin(website.url, href)
                        break
            except:
                continue
        
        if not title or not content:
            return None
        
        # Clean content
        content = self.clean_content(content)
            
        return {
            'website_name': website.name,
            'website_url': website.url,
            'content_type': website.type,
            'title': title,
            'content_text': content[:800],  # Limit content length
            'full_url': link,
            'publication_date': publication_date,
            'content_hash': self.generate_hash(title + content),
            'priority': website.priority
        }
    
    def clean_content(self, text: str) -> str:
        """Clean and normalize content text"""
        if not text:
            return ""
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove common unwanted patterns
        unwanted_patterns = [
            r'Read more.*$',
            r'Continue reading.*$',
            r'\.\.\..*$',
            r'\[.*\]',  # Remove square brackets
        ]
        
        for pattern in unwanted_patterns:
            text = re.sub(pattern, '', text)
        
        return text.strip()
    
    def parse_date(self, date_text: Optional[str]) -> Optional[datetime]:
        """Parse various date formats"""
        if not date_text:
            return None
            
        # Common date patterns
        patterns = [
            r'(\d{4}-\d{2}-\d{2})',
            r'(\d{2}/\d{2}/\d{4})',
            r'(\d{1,2}\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4})',
            r'(\d{1,2}\s+\w+\s+\d{4})',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, date_text)
            if match:
                date_str = match.group(1)
                for fmt in ['%Y-%m-%d', '%d/%m/%Y', '%d %b %Y', '%d %B %Y', '%b %d, %Y']:
                    try:
                        return datetime.strptime(date_str, fmt)
                    except ValueError:
                        continue
        
        # If no specific date found, assume recent
        return datetime.now() - timedelta(days=1)
    
    def is_recent(self, date: Optional[datetime]) -> bool:
        """Check if content is from the last month"""
        if not date:
            return True  # Include undated content
        return date >= datetime.now() - timedelta(days=30)
    
    def generate_hash(self, text: str) -> str:
        """Generate simple hash for content deduplication"""
        import hashlib
        return hashlib.md5(text.encode()).hexdigest()

# ---------- Summary Generator with DeepSeek ----------
class SummaryGenerator:
    def __init__(self, config: PDSummaryConfig):
        self.config = config
    
    def generate_monthly_summary(self, contents: List[Dict]) -> Dict[str, Any]:
        """Generate monthly summary using AI"""
        if not contents:
            return self.generate_empty_summary()
        
        # Group by content type
        research_articles = [c for c in contents if c['content_type'] == 'research']
        clinical_trials = [c for c in contents if c['content_type'] == 'clinical_trials']
        news_articles = [c for c in contents if c['content_type'] == 'news']
        foundation_updates = [c for c in contents if c['content_type'] == 'foundation']
        
        # Prepare context for AI
        context = self.prepare_summary_context(
            research_articles, clinical_trials, news_articles, foundation_updates
        )
        
        # Try DeepSeek first, then basic summary
        if self.config.deepseek_api_key:
            return self.generate_deepseek_summary(context)
        else:
            return self.generate_basic_summary(context)
    
    def prepare_summary_context(self, research, trials, news, foundation):
        """Prepare context for summary generation"""
        # Create sample content for the summary
        sample_content = []
        for category in [research, trials, news, foundation]:
            for item in category[:2]:  # Take 2 from each category
                sample_content.append(f"Title: {item['title']}\nContent: {item['content_text'][:200]}...")
        
        return {
            'research_count': len(research),
            'trials_count': len(trials),
            'news_count': len(news),
            'foundation_count': len(foundation),
            'sample_content': sample_content,
            'total_articles': len(research) + len(trials) + len(news) + len(foundation)
        }
    
    def generate_deepseek_summary(self, context: Dict) -> Dict[str, Any]:
        """Generate summary using DeepSeek API"""
        try:
            # Prepare the prompt
            prompt = self.create_summary_prompt(context)
            
            # Make API request to DeepSeek
            headers = {
                "Authorization": f"Bearer {self.config.deepseek_api_key}",
                "Content-Type": "application/json"
            }
            
            data = {
                "model": "deepseek-chat",
                "messages": [
                    {"role": "system", "content": "You are a Parkinson's Disease research analyst. Create comprehensive monthly summaries of PD research and developments."},
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.7,
                "max_tokens": 2000
            }
            
            response = requests.post(
                "https://api.deepseek.com/chat/completions",
                headers=headers,
                json=data,
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                summary_text = result['choices'][0]['message']['content']
                
                return {
                    'summary_text': summary_text,
                    'key_findings': self.extract_key_findings(summary_text),
                    'website_count': len(PD_WEBSITES),
                    'content_count': context['total_articles']
                }
            else:
                logging.error(f"DeepSeek API error: {response.status_code} - {response.text}")
                return self.generate_basic_summary(context)
            
        except Exception as e:
            logging.error(f"DeepSeek summary generation failed: {e}")
            return self.generate_basic_summary(context)
    
    def create_summary_prompt(self, context: Dict) -> str:
        """Create prompt for AI summary generation"""
        sample_text = "\n\n".join(context['sample_content'][:6])  # Show first 6 samples
        
        return f"""
        Create a comprehensive monthly summary of Parkinson's Disease research and developments.

        Statistics:
        - Research Articles: {context['research_count']}
        - Clinical Trials: {context['trials_count']}
        - News Articles: {context['news_count']}
        - Foundation Updates: {context['foundation_count']}
        - Total Articles: {context['total_articles']}

        Sample Content:
        {sample_text}

        Please structure your summary with these sections:
        1. EXECUTIVE SUMMARY - Overall highlights and key developments
        2. RESEARCH BREAKTHROUGHS - New scientific findings and studies
        3. CLINICAL TRIALS UPDATE - New trials and research opportunities
        4. PATIENT RESOURCES - New tools, apps, and support resources
        5. COMMUNITY INITIATIVES - Foundation activities and awareness campaigns
        6. FUTURE OUTLOOK - Emerging trends and what to watch for

        Focus on the most significant developments and their potential impact on Parkinson's Disease treatment, research, and patient care.
        Make it informative yet accessible for both researchers and patients.
        """
    
    def extract_key_findings(self, summary_text: str) -> List[str]:
        """Extract key findings from summary text"""
        sentences = summary_text.split('. ')
        key_indicators = ['breakthrough', 'significant', 'important', 'key finding', 'major', 'novel', 
                         'promising', 'innovative', 'groundbreaking', 'notable']
        
        key_sentences = []
        for sentence in sentences:
            if any(indicator in sentence.lower() for indicator in key_indicators):
                cleaned = sentence.strip()
                if len(cleaned) > 20:  # Avoid very short sentences
                    key_sentences.append(cleaned)
        
        return key_sentences[:8]  # Limit to top 8
    
    def generate_basic_summary(self, context: Dict) -> Dict[str, Any]:
        """Generate basic summary without AI"""
        summary = f"""
        PARKINSON'S DISEASE MONTHLY SUMMARY
        {datetime.now().strftime('%B %Y')}
        
        OVERVIEW:
        • Research Articles: {context['research_count']}
        • Clinical Trials: {context['trials_count']} 
        • News Updates: {context['news_count']}
        • Foundation Activities: {context['foundation_count']}
        • Total Content: {context['total_articles']} articles
        
        This month, we monitored {len(PD_WEBSITES)} major Parkinson's Disease websites and resources.
        The landscape shows continued activity across research, clinical development, and patient support.
        
        KEY AREAS OF ACTIVITY:
        - New research publications and findings
        - Ongoing and new clinical trials
        - Patient education and support resources
        - Foundation initiatives and awareness campaigns
        
        For detailed information on specific developments, please refer to the individual articles in our database.
        """
        
        return {
            'summary_text': summary,
            'key_findings': [
                f"Monitored {len(PD_WEBSITES)} PD websites and resources",
                f"Found {context['total_articles']} relevant articles and updates",
                "Content spans research, clinical trials, news, and foundation activities"
            ],
            'website_count': len(PD_WEBSITES),
            'content_count': context['total_articles']
        }
    
    def generate_empty_summary(self) -> Dict[str, Any]:
        """Generate summary when no content is found"""
        return {
            'summary_text': f"No new Parkinson's Disease content found for {datetime.now().strftime('%B %Y')} across {len(PD_WEBSITES)} monitored websites.",
            'key_findings': ["No significant developments reported this month"],
            'website_count': len(PD_WEBSITES),
            'content_count': 0
        }

# ---------- Main Agent Class ----------
#!/usr/bin/env python3
"""
monthly_pd_summary_agent_fixed.py
Fixed version that always generates a new summary.
"""
# ... (keep all the same imports and configuration as before)

class PDSummaryAgent:
    def __init__(self, dsn: str):
        self.dsn = dsn
        self.config = PDSummaryConfig()
        self.scraper = PDContentScraper(self.config)
        self.summarizer = SummaryGenerator(self.config)
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger("PDSummaryAgent")
    
    def ensure_schema(self, cur):
        """Ensure monitoring schema exists"""
        try:
            cur.execute(DDL_PD_MONITORING)
        except Exception as e:
            self.logger.warning(f"Schema creation might have partial errors: {e}")
    
    def scrape_all_websites(self) -> List[Dict[str, Any]]:
        """Scrape all PD websites"""
        all_content = []
        successful_scrapes = 0
        
        for website in PD_WEBSITES:
            self.logger.info(f"Scraping {website.name}...")
            try:
                content = self.scraper.scrape_website(website)
                all_content.extend(content)
                successful_scrapes += 1
                self.logger.info(f"  Found {len(content)} articles")
                
                # Be respectful to servers
                time.sleep(1)
            except Exception as e:
                self.logger.error(f"  Failed to scrape {website.name}: {e}")
                continue
        
        # Deduplicate content
        seen_hashes = set()
        unique_content = []
        for item in all_content:
            if item['content_hash'] not in seen_hashes:
                seen_hashes.add(item['content_hash'])
                unique_content.append(item)
        
        self.logger.info(f"Scraped {len(unique_content)} unique articles from {successful_scrapes}/{len(PD_WEBSITES)} websites")
        return unique_content
    
    def store_content(self, cur, content: List[Dict]):
        """Store scraped content in database"""
        stored_count = 0
        for item in content:
            try:
                cur.execute("""
                    INSERT INTO pd_monitoring.website_content 
                    (website_name, website_url, content_type, title, content_text, full_url, publication_date, content_hash, priority)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (content_hash) DO NOTHING
                """, (
                    item['website_name'], item['website_url'], item['content_type'],
                    item['title'], item['content_text'], item['full_url'],
                    item['publication_date'], item['content_hash'], item['priority']
                ))
                if cur.rowcount > 0:
                    stored_count += 1
            except Exception as e:
                self.logger.warning(f"Failed to store article '{item['title'][:50]}...': {e}")
                continue
        
        self.logger.info(f"Stored {stored_count} new articles in database")
    
    def generate_and_store_summary(self, cur, content: List[Dict]):
        """Generate and store monthly summary - ALWAYS CREATE NEW"""
        current_month = datetime.now().replace(
            day=1, hour=0, minute=0, second=0, microsecond=0
        )

        # DELETE existing summary for this month to always create fresh
        cur.execute(
            """
        DELETE FROM pd_monitoring.monthly_summaries 
        WHERE summary_month = %s
    """,
            (current_month,),
        )

        # Generate summary
        summary_data = self.summarizer.generate_monthly_summary(content)

        # Store summary
        cur.execute(
            """
        INSERT INTO pd_monitoring.monthly_summaries 
        (summary_month, summary_text, key_findings, website_count, content_count)
        VALUES (%s, %s, %s, %s, %s)
    """,
            (
                current_month,
                summary_data["summary_text"],
                json.dumps(summary_data["key_findings"]),
                summary_data["website_count"],
                summary_data["content_count"],
            ),
        )

        self.logger.info(
            f"Generated NEW monthly summary for {current_month.strftime('%B %Y')}"
        )
    
    def run(self) -> Dict[str, Any]:
        """Main agent execution"""
        try:
            with psycopg.connect(self.dsn) as conn, conn.cursor() as cur:
                self.ensure_schema(cur)
                
                # Scrape websites
                self.logger.info("Starting PD website monitoring...")
                content = self.scrape_all_websites()
                
                # Store content
                self.store_content(cur, content)
                
                # Generate monthly summary (always new)
                self.generate_and_store_summary(cur, content)
                
                conn.commit()
                
                return {
                    'status': 'success',
                    'websites_monitored': len(PD_WEBSITES),
                    'articles_found': len(content),
                    'summary_generated': True
                }
                
        except Exception as e:
            self.logger.error(f"PD Summary Agent failed: {e}")
            return {
                'status': 'error',
                'error': str(e)
            }

# ---------- Main Execution ----------
def main():
    """Main entry point"""
    try:
        agent = PDSummaryAgent(PG_DSN)
        results = agent.run()
        
        if results['status'] == 'success':
            print(f"PD_SUMMARY_COMPLETED websites={results['websites_monitored']} "
                  f"articles={results['articles_found']} summary_generated={results['summary_generated']}")
        else:
            print(f"PD_SUMMARY_FAILED error={results['error']}")
            
    except Exception as e:
        logging.error(f"PD Summary Agent failed: {e}")
        print(f"PD_SUMMARY_FAILED error={str(e)}")

if __name__ == "__main__":
    main()
