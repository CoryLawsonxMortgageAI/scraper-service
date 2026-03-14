"""
AI Tools Directory - Scraper Service
Main entry point for the web scraping microservice
"""

import asyncio
import os
from contextlib import asynccontextmanager
from typing import Optional, List
from datetime import datetime

from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, HttpUrl, Field
from supabase import create_client, Client
import uvicorn
from dotenv import load_dotenv

from spiders.aitools_spider import AIToolsSpider
from processors.data_cleaner import DataCleaner
from processors.ai_classifier import AIClassifier

# Load environment variables
load_dotenv()

# Configuration
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY")
SCRAPER_API_KEY = os.getenv("SCRAPER_API_KEY", "dev-key")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")

# Initialize Supabase client
supabase: Optional[Client] = None
if SUPABASE_URL and SUPABASE_KEY:
    supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

# Pydantic models
class ScrapeRequest(BaseModel):
    url: HttpUrl
    priority: int = Field(default=5, ge=1, le=10)
    source_type: str = Field(default="api", pattern="^(manual|auto_discovery|api|bulk_import)$")
    use_ai: bool = Field(default=True)


class ScrapeBatchRequest(BaseModel):
    urls: List[HttpUrl]
    priority: int = Field(default=5, ge=1, le=10)
    source_type: str = Field(default="api", pattern="^(manual|auto_discovery|api|bulk_import)$")


class ScrapeResponse(BaseModel):
    success: bool
    queue_id: Optional[str] = None
    message: str
    estimated_time: int = 30


class ProcessQueueResponse(BaseModel):
    success: bool
    message: str
    processed: int = 0


class HealthResponse(BaseModel):
    status: str
    timestamp: datetime
    version: str = "1.0.0"


# API Key dependency
async def verify_api_key(x_scraper_api_key: str = Header(...)):
    if x_scraper_api_key != SCRAPER_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return x_scraper_api_key


# Lifespan context manager
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events"""
    # Startup
    print("🚀 Scraper service starting up...")
    if supabase:
        print("✅ Connected to Supabase")
    else:
        print("⚠️ Supabase not configured")
    
    yield
    
    # Shutdown
    print("🛑 Scraper service shutting down...")


# Create FastAPI app
app = FastAPI(
    title="AI Tools Scraper Service",
    description="Web scraping service for AI Tools Directory",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_model=dict)
async def root():
    """Root endpoint"""
    return {
        "service": "AI Tools Scraper Service",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        timestamp=datetime.utcnow(),
    )


@app.post("/api/v1/scrape", response_model=ScrapeResponse)
async def scrape_single(
    request: ScrapeRequest,
    background_tasks: BackgroundTasks,
    api_key: str = Depends(verify_api_key),
):
    """
    Scrape a single URL and add to processing queue.
    If the URL is already in queue, returns existing queue ID.
    """
    if not supabase:
        raise HTTPException(status_code=503, detail="Database not configured")
    
    url_str = str(request.url)
    
    # Check if URL is already in queue
    existing = supabase.table("scraping_queue") \
        .select("id, status") \
        .eq("url", url_str) \
        .in_("status", ["pending", "processing"]) \
        .execute()
    
    if existing.data:
        return ScrapeResponse(
            success=True,
            queue_id=existing.data[0]["id"],
            message="URL already in queue",
            estimated_time=30,
        )
    
    # Add to queue
    result = supabase.table("scraping_queue").insert({
        "url": url_str,
        "priority": request.priority,
        "source_type": request.source_type,
        "status": "pending",
        "retry_count": 0,
        "max_retries": 3,
        "scheduled_at": datetime.utcnow().isoformat(),
    }).execute()
    
    if not result.data:
        raise HTTPException(status_code=500, detail="Failed to add to queue")
    
    queue_id = result.data[0]["id"]
    
    # Trigger background processing
    background_tasks.add_task(process_queue_item, queue_id, url_str, request.use_ai)
    
    return ScrapeResponse(
        success=True,
        queue_id=queue_id,
        message="URL added to scraping queue",
        estimated_time=30,
    )


@app.post("/api/v1/scrape/batch", response_model=ScrapeResponse)
async def scrape_batch(
    request: ScrapeBatchRequest,
    background_tasks: BackgroundTasks,
    api_key: str = Depends(verify_api_key),
):
    """Scrape multiple URLs in batch"""
    if not supabase:
        raise HTTPException(status_code=503, detail="Database not configured")
    
    urls = [str(url) for url in request.urls]
    
    # Check for existing URLs in queue
    existing = supabase.table("scraping_queue") \
        .select("url") \
        .in_("url", urls) \
        .in_("status", ["pending", "processing"]) \
        .execute()
    
    existing_urls = {item["url"] for item in existing.data}
    new_urls = [url for url in urls if url not in existing_urls]
    
    if not new_urls:
        return ScrapeResponse(
            success=True,
            message="All URLs already in queue",
            estimated_time=0,
        )
    
    # Add new URLs to queue
    queue_items = [
        {
            "url": url,
            "priority": request.priority,
            "source_type": request.source_type,
            "status": "pending",
            "retry_count": 0,
            "max_retries": 3,
            "scheduled_at": datetime.utcnow().isoformat(),
        }
        for url in new_urls
    ]
    
    result = supabase.table("scraping_queue").insert(queue_items).execute()
    
    if not result.data:
        raise HTTPException(status_code=500, detail="Failed to add to queue")
    
    # Trigger background processing for each item
    for item in result.data:
        background_tasks.add_task(
            process_queue_item, 
            item["id"], 
            item["url"],
            True
        )
    
    return ScrapeResponse(
        success=True,
        message=f"Added {len(result.data)} URLs to queue",
        estimated_time=len(result.data) * 30,
    )


@app.post("/api/v1/process-queue", response_model=ProcessQueueResponse)
async def trigger_queue_processing(
    background_tasks: BackgroundTasks,
    limit: int = 10,
    api_key: str = Depends(verify_api_key),
):
    """Trigger processing of pending queue items"""
    if not supabase:
        raise HTTPException(status_code=503, detail="Database not configured")
    
    # Get pending items
    result = supabase.table("scraping_queue") \
        .select("id, url") \
        .eq("status", "pending") \
        .order("priority", desc=True) \
        .order("created_at") \
        .limit(limit) \
        .execute()
    
    if not result.data:
        return ProcessQueueResponse(
            success=True,
            message="No pending items in queue",
            processed=0,
        )
    
    # Process each item in background
    for item in result.data:
        background_tasks.add_task(
            process_queue_item,
            item["id"],
            item["url"],
            True
        )
    
    return ProcessQueueResponse(
        success=True,
        message=f"Processing {len(result.data)} queue items",
        processed=len(result.data),
    )


@app.get("/api/v1/queue/{queue_id}/status")
async def get_queue_status(
    queue_id: str,
    api_key: str = Depends(verify_api_key),
):
    """Get status of a queue item"""
    if not supabase:
        raise HTTPException(status_code=503, detail="Database not configured")
    
    result = supabase.table("scraping_queue") \
        .select("*, tool:processed_tool_id(id, name, slug, status)") \
        .eq("id", queue_id) \
        .execute()
    
    if not result.data:
        raise HTTPException(status_code=404, detail="Queue item not found")
    
    return {"data": result.data[0]}


@app.patch("/api/v1/queue/{queue_id}")
async def update_queue_item(
    queue_id: str,
    status: str,
    scraped_data: Optional[dict] = None,
    error_message: Optional[str] = None,
    processed_tool_id: Optional[str] = None,
    api_key: str = Depends(verify_api_key),
):
    """Update queue item status (called by worker)"""
    if not supabase:
        raise HTTPException(status_code=503, detail="Database not configured")
    
    update_data = {"status": status, "updated_at": datetime.utcnow().isoformat()}
    
    if status == "processing":
        update_data["started_at"] = datetime.utcnow().isoformat()
    elif status in ["completed", "failed"]:
        update_data["completed_at"] = datetime.utcnow().isoformat()
    
    if scraped_data is not None:
        update_data["scraped_data"] = scraped_data
    if error_message is not None:
        update_data["error_message"] = error_message
    if processed_tool_id is not None:
        update_data["processed_tool_id"] = processed_tool_id
    
    result = supabase.table("scraping_queue") \
        .update(update_data) \
        .eq("id", queue_id) \
        .execute()
    
    return {"success": True, "data": result.data[0] if result.data else None}


async def process_queue_item(queue_id: str, url: str, use_ai: bool = True):
    """Process a single queue item"""
    print(f"🔄 Processing queue item {queue_id}: {url}")
    
    try:
        # Update status to processing
        if supabase:
            supabase.table("scraping_queue") \
                .update({
                    "status": "processing",
                    "started_at": datetime.utcnow().isoformat(),
                }) \
                .eq("id", queue_id) \
                .execute()
        
        # Initialize spider and scrape
        spider = AIToolsSpider()
        scraped_data = await spider.scrape_url(url)
        
        if not scraped_data:
            raise Exception("No data scraped from URL")
        
        # Clean and normalize data
        cleaner = DataCleaner()
        cleaned_data = cleaner.clean(scraped_data)
        
        # AI classification (optional)
        if use_ai:
            try:
                classifier = AIClassifier()
                classification = classifier.classify(cleaned_data)
                cleaned_data.update(classification)
            except Exception as e:
                print(f"⚠️ AI classification failed: {e}")
        
        # Create tool in database
        if supabase:
            # Check if tool already exists
            existing = supabase.table("tools") \
                .select("id") \
                .eq("website_url", url) \
                .execute()
            
            if existing.data:
                tool_id = existing.data[0]["id"]
                # Update existing tool with scraped data
                supabase.table("tools") \
                    .update({
                        "description": cleaned_data.get("description", ""),
                        "features": cleaned_data.get("features", []),
                        "tags": cleaned_data.get("tags", []),
                        "company_name": cleaned_data.get("company_name"),
                        "updated_at": datetime.utcnow().isoformat(),
                    }) \
                    .eq("id", tool_id) \
                    .execute()
            else:
                # Create new tool
                tool_result = supabase.table("tools").insert({
                    "name": cleaned_data["name"],
                    "slug": cleaned_data.get("slug", ""),
                    "description": cleaned_data["description"],
                    "short_description": cleaned_data.get("short_description", ""),
                    "website_url": url,
                    "logo_url": cleaned_data.get("logo_url"),
                    "pricing_model": cleaned_data.get("pricing_model"),
                    "tags": cleaned_data.get("tags", []),
                    "features": cleaned_data.get("features", []),
                    "status": "pending",
                    "created_at": datetime.utcnow().isoformat(),
                    "updated_at": datetime.utcnow().isoformat(),
                }).execute()
                
                tool_id = tool_result.data[0]["id"] if tool_result.data else None
            
            # Update queue item as completed
            supabase.table("scraping_queue") \
                .update({
                    "status": "completed",
                    "completed_at": datetime.utcnow().isoformat(),
                    "scraped_data": cleaned_data,
                    "processed_tool_id": tool_id,
                }) \
                .eq("id", queue_id) \
                .execute()
        
        print(f"✅ Completed processing {queue_id}")
        
    except Exception as e:
        print(f"❌ Error processing {queue_id}: {e}")
        
        # Update queue item as failed
        if supabase:
            # Get current retry count
            result = supabase.table("scraping_queue") \
                .select("retry_count, max_retries") \
                .eq("id", queue_id) \
                .execute()
            
            if result.data:
                retry_count = result.data[0]["retry_count"]
                max_retries = result.data[0]["max_retries"]
                
                if retry_count < max_retries:
                    # Retry later
                    supabase.table("scraping_queue") \
                        .update({
                            "status": "pending",
                            "retry_count": retry_count + 1,
                            "error_message": str(e),
                        }) \
                        .eq("id", queue_id) \
                        .execute()
                else:
                    # Mark as failed
                    supabase.table("scraping_queue") \
                        .update({
                            "status": "failed",
                            "completed_at": datetime.utcnow().isoformat(),
                            "error_message": str(e),
                        }) \
                        .eq("id", queue_id) \
                        .execute()


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
