"""
Data Cleaner - Normalize and validate scraped data
"""

import re
from typing import Dict, Any, List, Optional
from urllib.parse import urlparse
import validators


class DataCleaner:
    """Clean and normalize scraped tool data"""
    
    def __init__(self):
        self.common_stopwords = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have',
            'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
        }
        
        self.ai_related_keywords = {
            'ai', 'artificial intelligence', 'machine learning', 'ml', 'deep learning',
            'neural network', 'nlp', 'natural language', 'computer vision', 'llm',
            'large language model', 'generative ai', 'genai', 'automation',
        }
    
    def clean(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Main entry point to clean scraped data"""
        cleaned = data.copy()
        
        # Clean individual fields
        cleaned['name'] = self._clean_name(cleaned.get('name', ''))
        cleaned['description'] = self._clean_description(cleaned.get('description', ''))
        cleaned['short_description'] = self._clean_short_description(
            cleaned.get('short_description', ''), 
            cleaned.get('description', '')
        )
        cleaned['website_url'] = self._clean_url(cleaned.get('website_url', ''))
        cleaned['logo_url'] = self._clean_optional_url(cleaned.get('logo_url'))
        cleaned['slug'] = self._generate_slug(cleaned.get('name', ''))
        cleaned['tags'] = self._generate_tags(cleaned)
        cleaned['features'] = self._clean_features(cleaned.get('features', []))
        cleaned['pricing_model'] = self._normalize_pricing(cleaned.get('pricing_model'))
        cleaned['company_name'] = self._clean_company_name(cleaned.get('company_name'), cleaned.get('name', ''))
        
        # Validate and filter
        cleaned = self._validate(cleaned)
        
        return cleaned
    
    def _clean_name(self, name: str) -> str:
        """Clean tool name"""
        if not name:
            return "Unnamed Tool"
        
        # Remove extra whitespace
        name = ' '.join(name.split())
        
        # Remove common suffixes
        suffixes = [
            r'\s*-\s*(Official|Home|AI|Website|App)\s*$',
            r'\s*\|\s*(Official|Home|AI|Website|App)\s*$',
            r'\s*::\s*(Official|Home|AI|Website|App)\s*$',
            r'\s+Home\s*$',
            r'\s+Official\s*$',
        ]
        
        for pattern in suffixes:
            name = re.sub(pattern, '', name, flags=re.I)
        
        # Capitalize properly
        name = name.strip()
        if name.isupper() or name.islower():
            name = name.title()
        
        return name[:255]
    
    def _clean_description(self, description: str) -> str:
        """Clean and normalize description"""
        if not description:
            return ""
        
        # Remove HTML tags
        description = re.sub(r'<[^>]+>', ' ', description)
        
        # Normalize whitespace
        description = ' '.join(description.split())
        
        # Remove excessive punctuation
        description = re.sub(r'\.{3,}', '...', description)
        description = re.sub(r'!{2,}', '!', description)
        description = re.sub(r'\?{2,}', '?', description)
        
        # Remove marketing fluff patterns
        fluff_patterns = [
            r'Learn more about.*$',
            r'Click here.*$',
            r'Read more.*$',
            r'Discover how.*$',
            r'Find out.*$',
        ]
        
        for pattern in fluff_patterns:
            description = re.sub(pattern, '', description, flags=re.I)
        
        return description.strip()[:5000]
    
    def _clean_short_description(self, short_desc: str, full_desc: str) -> str:
        """Generate or clean short description"""
        if short_desc and len(short_desc) >= 20:
            cleaned = ' '.join(short_desc.split())
            return cleaned[:500]
        
        # Generate from full description
        if full_desc:
            # Take first sentence
            sentences = re.split(r'(?<=[.!?])\s+', full_desc)
            if sentences:
                first = sentences[0].strip()
                if len(first) >= 50 and len(first) <= 500:
                    return first
                elif len(first) > 500:
                    return first[:497] + '...'
        
        return ""
    
    def _clean_url(self, url: str) -> str:
        """Clean and validate URL"""
        if not url:
            return ""
        
        # Ensure https
        if url.startswith('http://'):
            url = 'https://' + url[7:]
        elif not url.startswith('https://'):
            url = 'https://' + url
        
        # Remove trailing slash
        url = url.rstrip('/')
        
        # Validate
        if not validators.url(url):
            raise ValueError(f"Invalid URL: {url}")
        
        return url
    
    def _clean_optional_url(self, url: Optional[str]) -> Optional[str]:
        """Clean optional URL field"""
        if not url:
            return None
        
        try:
            return self._clean_url(url)
        except ValueError:
            return None
    
    def _generate_slug(self, name: str) -> str:
        """Generate URL-friendly slug"""
        if not name:
            return "unnamed-tool"
        
        # Convert to lowercase
        slug = name.lower()
        
        # Replace special characters with hyphens
        slug = re.sub(r'[^a-z0-9]+', '-', slug)
        
        # Remove multiple hyphens
        slug = re.sub(r'-+', '-', slug)
        
        # Trim hyphens
        slug = slug.strip('-')
        
        return slug or "unnamed-tool"
    
    def _generate_tags(self, data: Dict[str, Any]) -> List[str]:
        """Generate tags from scraped data"""
        tags = set()
        
        # Extract from description and features
        text = ' '.join([
            data.get('description', ''),
            data.get('short_description', ''),
            ' '.join(data.get('features', [])),
            data.get('meta', {}).get('description', ''),
        ]).lower()
        
        # AI-related tags
        ai_tags = {
            'ai': ['ai', 'artificial intelligence'],
            'machine-learning': ['machine learning', 'ml'],
            'nlp': ['natural language', 'nlp', 'text processing', 'language model'],
            'computer-vision': ['computer vision', 'image recognition', 'vision ai'],
            'generative-ai': ['generative ai', 'genai', 'generative'],
            'chatbot': ['chatbot', 'chat bot', 'conversational ai', 'virtual assistant'],
            'automation': ['automation', 'automated', 'workflow'],
            'analytics': ['analytics', 'analysis', 'insights', 'data'],
            'productivity': ['productivity', 'efficiency', 'workflow'],
            'creative': ['creative', 'design', 'art', 'content creation'],
            'code': ['code', 'coding', 'developer', 'programming', 'software'],
            'voice': ['voice', 'speech', 'audio', 'sound'],
            'video': ['video', 'animation', 'motion'],
        }
        
        for tag, keywords in ai_tags.items():
            for keyword in keywords:
                if keyword in text:
                    tags.add(tag)
                    break
        
        # Use case based tags
        use_cases = {
            'writing': ['write', 'writing', 'content', 'copywriting', 'blog'],
            'marketing': ['marketing', 'seo', 'social media', 'ads'],
            'development': ['develop', 'coding', 'programming', 'github', 'api'],
            'design': ['design', 'graphic', 'ui', 'ux', 'interface'],
            'business': ['business', 'enterprise', 'company', 'organization'],
            'education': ['education', 'learn', 'teaching', 'student', 'course'],
        }
        
        for tag, keywords in use_cases.items():
            for keyword in keywords:
                if keyword in text:
                    tags.add(tag)
                    break
        
        # Pricing tags
        pricing = data.get('pricing_model', '')
        if pricing:
            tags.add(pricing)
        
        return sorted(list(tags))[:15]
    
    def _clean_features(self, features: List[str]) -> List[str]:
        """Clean and deduplicate features"""
        if not features:
            return []
        
        cleaned = []
        seen = set()
        
        for feature in features:
            # Clean text
            feature = ' '.join(feature.split())
            feature = re.sub(r'<[^>]+>', '', feature)
            
            # Skip if too short or too long
            if len(feature) < 10 or len(feature) > 200:
                continue
            
            # Skip duplicates (case-insensitive)
            key = feature.lower()
            if key in seen:
                continue
            seen.add(key)
            
            # Capitalize first letter
            feature = feature[0].upper() + feature[1:]
            
            cleaned.append(feature)
        
        return cleaned[:10]
    
    def _normalize_pricing(self, pricing: Optional[str]) -> Optional[str]:
        """Normalize pricing model"""
        if not pricing:
            return None
        
        pricing = pricing.lower().strip()
        
        pricing_map = {
            'free': 'free',
            'freemium': 'freemium',
            'paid': 'paid',
            'premium': 'paid',
            'subscription': 'paid',
            'enterprise': 'enterprise',
            'contact': 'contact',
            'contact us': 'contact',
        }
        
        return pricing_map.get(pricing, pricing)
    
    def _clean_company_name(self, company_name: Optional[str], tool_name: str) -> str:
        """Clean company name"""
        if company_name and len(company_name) > 2:
            return company_name[:255]
        
        # Extract from tool name
        # Remove "AI" suffixes and similar
        company = re.sub(r'\s+(AI|App|Platform|Tool)\s*$', '', tool_name, flags=re.I)
        
        return company[:255]
    
    def _validate(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and filter cleaned data"""
        required_fields = ['name', 'description', 'website_url']
        
        for field in required_fields:
            if not data.get(field):
                raise ValueError(f"Required field missing: {field}")
        
        # Ensure arrays are not None
        data['tags'] = data.get('tags') or []
        data['features'] = data.get('features') or []
        
        # Validate URL format
        if not validators.url(data['website_url']):
            raise ValueError(f"Invalid website URL: {data['website_url']}")
        
        return data
