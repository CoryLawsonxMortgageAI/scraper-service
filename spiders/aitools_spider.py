"""
AI Tools Spider - Web scraper for AI tool websites
"""

import asyncio
import re
from typing import Optional, Dict, Any, List
from urllib.parse import urljoin, urlparse
import json

import httpx
from bs4 import BeautifulSoup
from fake_useragent import UserAgent
import tldextract
import validators


class AIToolsSpider:
    """Spider for scraping AI tool information from websites"""
    
    def __init__(self):
        self.ua = UserAgent()
        self.session: Optional[httpx.AsyncClient] = None
        
    async def __aenter__(self):
        self.session = httpx.AsyncClient(
            headers={
                "User-Agent": self.ua.random,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.5",
                "Accept-Encoding": "gzip, deflate, br",
                "DNT": "1",
                "Connection": "keep-alive",
            },
            timeout=httpx.Timeout(30.0, connect=10.0),
            follow_redirects=True,
            http2=True,
        )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.aclose()
    
    async def scrape_url(self, url: str) -> Optional[Dict[str, Any]]:
        """Main entry point to scrape a URL"""
        async with self:
            return await self._scrape_url_internal(url)
    
    async def _scrape_url_internal(self, url: str) -> Optional[Dict[str, Any]]:
        """Internal scraping logic"""
        try:
            # Validate URL
            if not validators.url(url):
                raise ValueError(f"Invalid URL: {url}")
            
            # Fetch main page
            print(f"📥 Fetching {url}")
            response = await self.session.get(url)
            response.raise_for_status()
            
            # Parse HTML
            soup = BeautifulSoup(response.text, 'lxml')
            
            # Extract domain info
            parsed_url = urlparse(url)
            domain = parsed_url.netloc
            ext = tldextract.extract(url)
            
            # Build scraped data
            data = {
                "name": self._extract_name(soup, domain, ext),
                "description": self._extract_description(soup),
                "short_description": self._extract_short_description(soup),
                "website_url": url,
                "logo_url": self._extract_logo(soup, url),
                "screenshot_url": None,  # Would require screenshot service
                "meta": self._extract_meta(soup),
                "features": self._extract_features(soup),
                "tags": [],
                "pricing_model": self._extract_pricing(soup),
                "company_name": self._extract_company_name(soup, ext),
                "social_links": self._extract_social_links(soup, url),
                "founded_year": None,
                "scraped_at": asyncio.get_event_loop().time(),
            }
            
            # Try to fetch additional pages for more info
            about_page = await self._fetch_about_page(url)
            if about_page:
                data["description"] = data["description"] or self._extract_description(about_page)
                data["company_name"] = data["company_name"] or self._extract_company_name(about_page, ext)
                data["founded_year"] = self._extract_founded_year(about_page)
            
            # Fetch pricing page
            pricing_page = await self._fetch_pricing_page(url)
            if pricing_page:
                data["pricing_model"] = data["pricing_model"] or self._extract_pricing(pricing_page)
            
            # Clean and validate
            data = self._clean_data(data)
            
            print(f"✅ Scraped {data.get('name', 'Unknown')}")
            return data
            
        except httpx.HTTPStatusError as e:
            print(f"❌ HTTP error for {url}: {e.response.status_code}")
            raise
        except httpx.RequestError as e:
            print(f"❌ Request error for {url}: {e}")
            raise
        except Exception as e:
            print(f"❌ Unexpected error scraping {url}: {e}")
            raise
    
    def _extract_name(self, soup: BeautifulSoup, domain: str, ext) -> str:
        """Extract tool name from various sources"""
        # Try common selectors
        selectors = [
            'h1',
            '.hero h1',
            '.banner h1',
            '[data-testid="product-name"]',
            '.product-name',
            '.app-name',
            'title',
        ]
        
        for selector in selectors:
            elem = soup.select_one(selector)
            if elem:
                name = elem.get_text(strip=True)
                # Clean up common suffixes
                name = re.sub(r'\s*[-|]\s*(AI|Home|Official|Website).*$', '', name, flags=re.I)
                if len(name) > 2 and len(name) < 100:
                    return name
        
        # Fallback to domain name
        return ext.domain.replace('-', ' ').replace('_', ' ').title()
    
    def _extract_description(self, soup: BeautifulSoup) -> str:
        """Extract main description"""
        # Try meta description first
        meta_desc = soup.find('meta', attrs={'name': 'description'})
        if meta_desc and meta_desc.get('content'):
            desc = meta_desc['content'].strip()
            if len(desc) > 50:
                return desc
        
        # Try OpenGraph description
        og_desc = soup.find('meta', attrs={'property': 'og:description'})
        if og_desc and og_desc.get('content'):
            desc = og_desc['content'].strip()
            if len(desc) > 50:
                return desc
        
        # Try common content selectors
        selectors = [
            '.hero p',
            '.hero-description',
            '[data-testid="product-description"]',
            '.product-description',
            '#about p',
            '.about p',
            'main p',
            '.content p',
        ]
        
        for selector in selectors:
            elem = soup.select_one(selector)
            if elem:
                text = elem.get_text(strip=True)
                if len(text) > 50 and len(text) < 2000:
                    return text
        
        return ""
    
    def _extract_short_description(self, soup: BeautifulSoup) -> str:
        """Extract one-sentence summary"""
        description = self._extract_description(soup)
        if description:
            # Take first sentence or first 150 chars
            sentences = description.split('.')
            short = sentences[0].strip() if sentences else description[:150]
            return short[:150]
        return ""
    
    def _extract_logo(self, soup: BeautifulSoup, base_url: str) -> Optional[str]:
        """Extract logo URL"""
        selectors = [
            'link[rel="icon"][sizes="32x32"]',
            'link[rel="icon"][sizes="64x64"]',
            'link[rel="icon"]',
            'link[rel="shortcut icon"]',
            'meta[property="og:image"]',
            '.logo img',
            'header img[src*="logo"]',
            'nav img[src*="logo"]',
        ]
        
        for selector in selectors:
            elem = soup.select_one(selector)
            if elem:
                src = elem.get('href') or elem.get('content') or elem.get('src')
                if src:
                    return urljoin(base_url, src)
        
        return None
    
    def _extract_meta(self, soup: BeautifulSoup) -> Dict[str, Any]:
        """Extract meta information"""
        meta = {
            "title": "",
            "description": "",
            "keywords": [],
        }
        
        # Title
        if soup.title:
            meta["title"] = soup.title.string or ""
        
        # Meta tags
        for tag in soup.find_all('meta'):
            name = tag.get('name', '').lower()
            prop = tag.get('property', '').lower()
            content = tag.get('content', '')
            
            if name == 'description' or prop == 'og:description':
                meta["description"] = content
            elif name == 'keywords':
                meta["keywords"] = [k.strip() for k in content.split(',') if k.strip()]
            elif prop == 'og:title':
                meta["og_title"] = content
            elif prop == 'og:image':
                meta["og_image"] = content
        
        return meta
    
    def _extract_features(self, soup: BeautifulSoup) -> List[str]:
        """Extract feature list"""
        features = []
        
        # Look for feature sections
        selectors = [
            '.features li',
            '.feature-list li',
            '[data-testid="feature"]',
            '.feature-item',
            '#features li',
            '.benefits li',
            '.feature-grid > div',
        ]
        
        for selector in selectors:
            elems = soup.select(selector)
            for elem in elems[:10]:  # Limit to 10 features
                text = elem.get_text(strip=True)
                if len(text) > 10 and len(text) < 200:
                    features.append(text)
        
        # Deduplicate
        seen = set()
        unique_features = []
        for f in features:
            key = f.lower()
            if key not in seen:
                seen.add(key)
                unique_features.append(f)
        
        return unique_features[:5]
    
    def _extract_pricing(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract pricing model"""
        text = soup.get_text().lower()
        
        # Look for pricing indicators
        if re.search(r'\bfree\b.*\bpaid\b|\bfreemium\b', text):
            return "freemium"
        elif re.search(r'\bfree\b', text) and not re.search(r'\$\d+|\bpaid\b|\bpremium\b', text):
            return "free"
        elif re.search(r'\$\d+|\bpaid\b|\bpremium\b|\bsubscription\b|\bpricing\b', text):
            return "paid"
        elif re.search(r'\benterprise\b|\bcontact\s+sales\b', text):
            return "enterprise"
        
        return None
    
    def _extract_company_name(self, soup: BeautifulSoup, ext) -> Optional[str]:
        """Extract company name"""
        # Try copyright text
        copyright_elem = soup.find(string=re.compile(r'©\s*\d{4}\s+(.+?)\s*[,\.]'))
        if copyright_elem:
            match = re.search(r'©\s*\d{4}\s+(.+?)\s*[,\.]', copyright_elem)
            if match:
                return match.group(1).strip()
        
        # Try footer
        footer = soup.find('footer')
        if footer:
            text = footer.get_text()
            match = re.search(r'©\s*\d{4}\s*[:]?\s*(.+?)(?:\s*[,.]|$)', text, re.MULTILINE)
            if match:
                return match.group(1).strip()
        
        # Fallback to domain
        return ext.domain.replace('-', ' ').replace('_', ' ').title()
    
    def _extract_social_links(self, soup: BeautifulSoup, base_url: str) -> Dict[str, str]:
        """Extract social media links"""
        social_links = {}
        
        patterns = {
            'twitter': r'twitter\.com|x\.com',
            'linkedin': r'linkedin\.com',
            'github': r'github\.com',
            'youtube': r'youtube\.com|youtu\.be',
            'facebook': r'facebook\.com',
            'instagram': r'instagram\.com',
            'discord': r'discord\.(gg|com)',
        }
        
        for link in soup.find_all('a', href=True):
            href = link['href']
            full_url = urljoin(base_url, href)
            
            for platform, pattern in patterns.items():
                if re.search(pattern, full_url, re.I) and platform not in social_links:
                    social_links[platform] = full_url
        
        return social_links
    
    def _extract_founded_year(self, soup: BeautifulSoup) -> Optional[int]:
        """Extract company founded year"""
        text = soup.get_text()
        
        # Look for "Founded in YYYY" or similar patterns
        patterns = [
            r'[Ff]ounded\s+(?:in\s+)?(\d{4})',
            r'[Ss]ince\s+(\d{4})',
            r'[Ee]stablished\s+(?:in\s+)?(\d{4})',
            r'©\s*(\d{4})',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                year = int(match.group(1))
                if 1990 <= year <= 2030:
                    return year
        
        return None
    
    async def _fetch_about_page(self, base_url: str) -> Optional[BeautifulSoup]:
        """Fetch and parse about page"""
        about_paths = ['/about', '/about-us', '/company', '/team']
        
        for path in about_paths:
            try:
                url = urljoin(base_url, path)
                response = await self.session.get(url)
                if response.status_code == 200:
                    return BeautifulSoup(response.text, 'lxml')
            except:
                continue
        
        return None
    
    async def _fetch_pricing_page(self, base_url: str) -> Optional[BeautifulSoup]:
        """Fetch and parse pricing page"""
        pricing_paths = ['/pricing', '/plans', '/cost', '/subscribe']
        
        for path in pricing_paths:
            try:
                url = urljoin(base_url, path)
                response = await self.session.get(url)
                if response.status_code == 200:
                    return BeautifulSoup(response.text, 'lxml')
            except:
                continue
        
        return None
    
    def _clean_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Clean and validate scraped data"""
        # Generate slug from name
        if data.get('name'):
            slug = data['name'].lower()
            slug = re.sub(r'[^a-z0-9]+', '-', slug)
            slug = slug.strip('-')
            data['slug'] = slug
        
        # Ensure required fields
        if not data.get('description') and data.get('short_description'):
            data['description'] = data['short_description']
        
        if not data.get('short_description') and data.get('description'):
            sentences = data['description'].split('.')
            data['short_description'] = sentences[0][:150] if sentences else data['description'][:150]
        
        # Clean description
        if data.get('description'):
            data['description'] = re.sub(r'\s+', ' ', data['description']).strip()
        
        # Limit features
        if data.get('features'):
            data['features'] = data['features'][:10]
        
        return data
