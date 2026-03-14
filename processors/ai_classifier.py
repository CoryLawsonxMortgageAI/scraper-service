"""
AI Classifier - Use AI to categorize and classify scraped tools
"""

import os
import json
import re
from typing import Dict, Any, List, Optional
from dataclasses import dataclass

import openai
from tenacity import retry, stop_after_attempt, wait_exponential


@dataclass
class ClassificationResult:
    """Result of AI classification"""
    suggested_categories: List[str]
    confidence_scores: Dict[str, float]
    suggested_tags: List[str]
    suggested_features: List[str]
    pricing_estimate: Optional[str]
    target_audience: Optional[str]
    use_cases: List[str]


class AIClassifier:
    """Use OpenAI API to classify and categorize tools"""
    
    # Category definitions
    CATEGORIES = {
        'text-writing': 'Text & Writing - AI tools for content creation, copywriting, and text generation',
        'image-design': 'Image & Design - AI image generators, designers, and visual content tools',
        'audio-voice': 'Audio & Voice - AI voice generators, audio editing, and speech recognition',
        'video-animation': 'Video & Animation - AI video generators, editors, and animation tools',
        'code-development': 'Code & Development - AI coding assistants, code generators, and dev tools',
        'business-productivity': 'Business & Productivity - AI tools for business automation and productivity',
        'marketing-seo': 'Marketing & SEO - AI marketing tools, SEO optimizers, and analytics',
        'chatbots-assistants': 'Chatbots & Assistants - AI chatbots, virtual assistants, and conversational AI',
        'data-analytics': 'Data & Analytics - AI data analysis, visualization, and business intelligence',
        'education-learning': 'Education & Learning - AI tutoring, learning platforms, and educational tools',
    }
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')
        if not self.api_key:
            raise ValueError("OpenAI API key required")
        
        self.client = openai.OpenAI(api_key=self.api_key)
        self.model = os.getenv('OPENAI_CLASSIFICATION_MODEL', 'gpt-4')
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    def classify(self, tool_data: Dict[str, Any]) -> Dict[str, Any]:
        """Classify a tool using AI"""
        
        # Prepare prompt
        categories_text = '\n'.join([f"- {k}: {v}" for k, v in self.CATEGORIES.items()])
        
        prompt = f"""You are an expert AI tools directory curator. Analyze the following AI tool and provide classification.

Tool Information:
Name: {tool_data.get('name', 'Unknown')}
Description: {tool_data.get('description', '')}
Features: {', '.join(tool_data.get('features', []))}
Current Tags: {', '.join(tool_data.get('tags', []))}
Current Pricing: {tool_data.get('pricing_model', 'Unknown')}

Available Categories:
{categories_text}

Provide your analysis in this exact JSON format:
{{
    "primary_category": "category-slug",
    "confidence": 0.95,
    "reasoning": "Brief explanation of why this category fits best",
    "suggested_tags": ["tag1", "tag2", "tag3", "tag4", "tag5"],
    "suggested_features": ["feature1", "feature2", "feature3"],
    "target_audience": "Description of ideal users",
    "use_cases": ["Use case 1", "Use case 2", "Use case 3"],
    "pricing_verified": true,
    "ai_capabilities": ["capability1", "capability2"]
}}

Rules:
- Choose the single best primary category
- Confidence should be 0.0 to 1.0
- Suggest 5-10 relevant tags
- Suggest 3-5 key features if not already present
- Verify if pricing model matches description
"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert AI tools directory curator. Always respond with valid JSON."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.3,
                max_tokens=1000,
                response_format={"type": "json_object"}
            )
            
            content = response.choices[0].message.content
            result = json.loads(content)
            
            # Convert to expected format
            return {
                'suggested_categories': [result.get('primary_category', '')],
                'confidence_scores': {result.get('primary_category', ''): result.get('confidence', 0.5)},
                'suggested_tags': result.get('suggested_tags', []),
                'suggested_features': result.get('suggested_features', []),
                'pricing_estimate': tool_data.get('pricing_model') if result.get('pricing_verified') else None,
                'target_audience': result.get('target_audience'),
                'use_cases': result.get('use_cases', []),
                'ai_capabilities': result.get('ai_capabilities', []),
            }
            
        except json.JSONDecodeError as e:
            print(f"❌ Failed to parse AI response: {e}")
            return self._fallback_classification(tool_data)
        except Exception as e:
            print(f"❌ AI classification error: {e}")
            return self._fallback_classification(tool_data)
    
    def _fallback_classification(self, tool_data: Dict[str, Any]) -> Dict[str, Any]:
        """Simple rule-based classification as fallback"""
        text = ' '.join([
            tool_data.get('name', ''),
            tool_data.get('description', ''),
            ' '.join(tool_data.get('features', [])),
            ' '.join(tool_data.get('tags', [])),
        ]).lower()
        
        # Category keywords
        category_keywords = {
            'text-writing': ['write', 'writing', 'text', 'content', 'copy', 'blog', 'article', 'essay'],
            'image-design': ['image', 'design', 'art', 'photo', 'picture', 'graphic', 'visual'],
            'audio-voice': ['audio', 'voice', 'speech', 'sound', 'music', 'podcast'],
            'video-animation': ['video', 'animation', 'movie', 'footage', 'clip', 'motion'],
            'code-development': ['code', 'coding', 'developer', 'programming', 'software', 'github', 'api'],
            'business-productivity': ['business', 'productivity', 'workflow', 'automation', 'enterprise'],
            'marketing-seo': ['marketing', 'seo', 'social media', 'ads', 'growth', 'analytics'],
            'chatbots-assistants': ['chatbot', 'assistant', 'chat', 'conversation', 'messaging'],
            'data-analytics': ['data', 'analytics', 'analysis', 'visualization', 'business intelligence'],
            'education-learning': ['education', 'learn', 'teaching', 'course', 'study', 'student'],
        }
        
        # Score each category
        scores = {}
        for category, keywords in category_keywords.items():
            score = sum(1 for kw in keywords if kw in text)
            if score > 0:
                scores[category] = score / len(keywords)
        
        # Get best category
        if scores:
            best_category = max(scores, key=scores.get)
            confidence = scores[best_category]
        else:
            best_category = 'business-productivity'
            confidence = 0.3
        
        # Generate tags from text
        tags = self._extract_keywords(text)
        
        return {
            'suggested_categories': [best_category],
            'confidence_scores': {best_category: confidence},
            'suggested_tags': tags,
            'suggested_features': [],
            'pricing_estimate': tool_data.get('pricing_model'),
            'target_audience': None,
            'use_cases': [],
            'ai_capabilities': [],
        }
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract relevant keywords from text"""
        # Common AI tool keywords
        keywords = [
            'ai', 'automation', 'generator', 'assistant', 'chatbot', 'writer',
            'analyzer', 'optimizer', 'creator', 'designer', 'transcriber',
            'translator', 'summarizer', 'classifier', 'predictor',
        ]
        
        found = [kw for kw in keywords if kw in text]
        
        # Add capability-based tags
        if 'generate' in text or 'create' in text:
            found.append('generation')
        if 'analyze' in text or 'analysis' in text:
            found.append('analytics')
        if 'automate' in text or 'workflow' in text:
            found.append('automation')
        
        return list(set(found))[:10]
    
    def suggest_improvements(self, tool_data: Dict[str, Any]) -> Dict[str, Any]:
        """Suggest improvements to tool description and metadata"""
        
        prompt = f"""You are an expert copywriter for AI tools. Suggest improvements for the following tool listing.

Current Information:
Name: {tool_data.get('name', '')}
Description: {tool_data.get('description', '')}
Short Description: {tool_data.get('short_description', '')}
Features: {tool_data.get('features', [])}

Provide suggestions in JSON format:
{{
    "improved_description": "Enhanced, SEO-friendly description (300-500 chars)",
    "improved_short_description": "Compelling one-liner (under 120 chars)",
    "additional_features": ["Suggested feature 1", "Suggested feature 2"],
    "seo_keywords": ["keyword1", "keyword2", "keyword3"],
    "value_proposition": "Clear statement of what makes this tool unique"
}}

Make descriptions:
- Clear and benefit-focused
- SEO-optimized
- Free of buzzwords
- Specific about capabilities"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert copywriter for AI tools. Respond with valid JSON only."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.7,
                max_tokens=800,
                response_format={"type": "json_object"}
            )
            
            return json.loads(response.choices[0].message.content)
            
        except Exception as e:
            print(f"❌ Improvement suggestion error: {e}")
            return {}
    
    def compare_with_competitors(self, tool_data: Dict[str, Any], competitors: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compare tool with competitors and suggest differentiation"""
        
        competitors_text = '\n\n'.join([
            f"{c.get('name')}: {c.get('description', '')[:200]}"
            for c in competitors[:3]
        ])
        
        prompt = f"""Compare this AI tool with its competitors and suggest differentiation strategies.

Tool: {tool_data.get('name')}
Description: {tool_data.get('description', '')}
Features: {tool_data.get('features', [])}

Competitors:
{competitors_text}

Provide analysis in JSON format:
{{
    "differentiation_opportunities": ["Opportunity 1", "Opportunity 2"],
    "unique_selling_points": ["USP 1", "USP 2"],
    "positioning_recommendation": "Recommended market position",
    "feature_gaps": ["Missing feature 1", "Missing feature 2"]
}}"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a competitive analyst for AI tools. Respond with valid JSON only."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.5,
                max_tokens=600,
                response_format={"type": "json_object"}
            )
            
            return json.loads(response.choices[0].message.content)
            
        except Exception as e:
            print(f"❌ Competitor comparison error: {e}")
            return {}


# Simple usage example
if __name__ == "__main__":
    import asyncio
    
    async def main():
        classifier = AIClassifier()
        
        test_tool = {
            "name": "AI Writer Pro",
            "description": "An advanced AI writing assistant that helps you create blog posts, articles, and marketing copy in minutes.",
            "features": [
                "Generate blog posts from outlines",
                "Create marketing copy",
                "SEO optimization suggestions",
                "Multiple tone options"
            ],
            "tags": ["writing", "content", "ai"],
            "pricing_model": "freemium"
        }
        
        result = classifier.classify(test_tool)
        print(json.dumps(result, indent=2))
    
    asyncio.run(main())
