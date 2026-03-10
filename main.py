import logging
import time
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime
import os
from dotenv import load_dotenv
from prometheus_client import Counter, Histogram, Gauge, generate_latest, REGISTRY

# Import app modules
from app.embeddings import embed, get_embedding_info
from app.cache import get_cached_response, set_cache, clear_cache, get_cache_stats
from app.llm_client import call_llm, get_model_info

load_dotenv()

# Configure logging
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# Prometheus Metrics
# ============================================================================

# Counters (increase only)
requests_total = Counter(
    'http_requests_total',
    'Total HTTP requests',
    ['method', 'endpoint', 'status']
)

cache_hits_total = Counter(
    'cache_hits_total',
    'Total cache hits'
)

cache_misses_total = Counter(
    'cache_misses_total',
    'Total cache misses'
)

llm_errors_total = Counter(
    'llm_errors_total',
    'Total LLM API errors'
)

# Histograms (measure latency)
request_duration_seconds = Histogram(
    'request_duration_seconds',
    'HTTP request duration in seconds',
    ['endpoint']
)

llm_response_time_seconds = Histogram(
    'llm_response_time_seconds',
    'LLM response time in seconds'
)

# Gauges (can go up or down)
active_requests = Gauge(
    'active_requests',
    'Number of active requests'
)

# Create FastAPI app
app = FastAPI(
    title="LLM Inference Gateway",
    description="Fast LLM inference with semantic caching",
    version="1.0.0"
)

# Rate limiting configuration
MAX_REQUESTS_PER_MINUTE = int(os.getenv("MAX_REQUESTS_PER_MINUTE", 60))
MAX_PROMPT_LENGTH = int(os.getenv("MAX_PROMPT_LENGTH", 5000))

# Track requests for rate limiting
request_times = []


# ============================================================================
# Request/Response Models
# ============================================================================

class QueryRequest(BaseModel):
    """LLM query request"""
    prompt: str = Field(
        ...,
        min_length=1,
        max_length=MAX_PROMPT_LENGTH,
        description="The prompt to send to the LLM"
    )


class QueryResponse(BaseModel):
    """LLM query response"""
    source: str = Field(
        ...,
        description="Source of response: 'cache' or 'llm'"
    )
    response: str = Field(
        ...,
        description="The LLM response"
    )
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Response timestamp"
    )
    processing_time_ms: float = Field(
        ...,
        description="Time to generate response in milliseconds"
    )


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    version: str
    timestamp: datetime
    cache_stats: Optional[dict] = None
    model_info: Optional[dict] = None


class ErrorResponse(BaseModel):
    """Error response"""
    error: str
    timestamp: datetime
    request_id: Optional[str] = None


# ============================================================================
# Middleware & Rate Limiting
# ============================================================================

def check_rate_limit():
    """Check if request is within rate limit"""
    now = time.time()
    
    # Remove old requests (outside the 1-minute window)
    global request_times
    request_times = [t for t in request_times if now - t < 60]
    
    if len(request_times) >= MAX_REQUESTS_PER_MINUTE:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded: {MAX_REQUESTS_PER_MINUTE} requests per minute"
        )
    
    request_times.append(now)


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    """Add request ID to all responses for tracing"""
    request_id = request.headers.get("X-Request-ID", str(int(time.time() * 1000)))
    request.state.request_id = request_id
    
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    
    return response


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    """Handle validation errors"""
    logger.warning(f"Validation error: {str(exc)}")
    return JSONResponse(
        status_code=400,
        content={
            "error": str(exc),
            "timestamp": datetime.utcnow().isoformat(),
            "request_id": request.state.request_id if hasattr(request.state, "request_id") else None
        }
    )


@app.exception_handler(RuntimeError)
async def runtime_error_handler(request: Request, exc: RuntimeError):
    """Handle runtime errors from LLM/embedding operations"""
    logger.error(f"Runtime error: {str(exc)}")
    return JSONResponse(
        status_code=503,
        content={
            "error": str(exc),
            "timestamp": datetime.utcnow().isoformat(),
            "request_id": request.state.request_id if hasattr(request.state, "request_id") else None
        }
    )


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint"""
    return PlainTextResponse(generate_latest(REGISTRY), media_type="text/plain; version=0.0.4")


@app.post("/query", response_model=QueryResponse)
async def query_llm(request: QueryRequest):
    """
    Query the LLM with prompt.
    
    Attempts to retrieve from cache first (semantic similarity matching).
    If not found, calls the LLM and caches the result.
    
    Returns:
        - source: 'cache' if retrieved from cache, 'llm' if newly generated
        - response: The LLM response text
        - processing_time_ms: Time to process the request
    """
    start_time = time.time()
    active_requests.inc()
    
    try:
        # Rate limiting
        check_rate_limit()
        
        # Validate input
        prompt = request.prompt.strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="Prompt cannot be empty")
        
        logger.info(f"Processing query: {prompt[:80]}...")
        
        # Generate embedding
        try:
            query_embedding = embed(prompt)
        except (ValueError, RuntimeError) as e:
            logger.error(f"Embedding failed: {e}")
            requests_total.labels(method='POST', endpoint='/query', status='503').inc()
            raise HTTPException(
                status_code=503,
                detail=f"Failed to generate embedding: {str(e)}"
            )
        
        # Check cache
        cached_response = get_cached_response(query_embedding)
        if cached_response:
            processing_time = (time.time() - start_time) * 1000
            logger.info(f"Cache hit for query, processing time: {processing_time:.2f}ms")
            cache_hits_total.inc()
            requests_total.labels(method='POST', endpoint='/query', status='200').inc()
            request_duration_seconds.labels(endpoint='/query').observe((time.time() - start_time))
            active_requests.dec()
            return QueryResponse(
                source="cache",
                response=cached_response,
                processing_time_ms=processing_time
            )
        
        # Call LLM
        cache_misses_total.inc()
        llm_start = time.time()
        try:
            llm_response = call_llm(prompt)
        except RuntimeError as e:
            logger.error(f"LLM call failed: {e}")
            llm_errors_total.inc()
            requests_total.labels(method='POST', endpoint='/query', status='503').inc()
            raise HTTPException(status_code=503, detail=str(e))
        
        llm_time = time.time() - llm_start
        llm_response_time_seconds.observe(llm_time)
        
        # Cache the response
        try:
            set_cache(prompt, query_embedding, llm_response)
        except Exception as e:
            logger.warning(f"Failed to cache response: {e}")
            # Don't fail the request just because caching failed
        
        processing_time = (time.time() - start_time) * 1000
        logger.info(f"LLM response generated, processing time: {processing_time:.2f}ms")
        
        requests_total.labels(method='POST', endpoint='/query', status='200').inc()
        request_duration_seconds.labels(endpoint='/query').observe((time.time() - start_time))
        active_requests.dec()
        
        return QueryResponse(
            source="llm",
            response=llm_response,
            processing_time_ms=processing_time
        )
    
    except HTTPException:
        active_requests.dec()
        raise
    except Exception as e:
        logger.error(f"Unexpected error processing query: {e}", exc_info=True)
        requests_total.labels(method='POST', endpoint='/query', status='500').inc()
        active_requests.dec()
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while processing your query"
        )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.
    
    Returns:
        - status: 'ok' or 'degraded'
        - version: API version
        - cache_stats: Cache statistics
        - model_info: LLM model information
    """
    try:
        cache_stats = get_cache_stats()
        model_info = get_model_info()
        
        status = "ok" if cache_stats.get("status") == "ok" else "degraded"
        
        return HealthResponse(
            status=status,
            version="1.0.0",
            timestamp=datetime.utcnow(),
            cache_stats=cache_stats,
            model_info=model_info
        )
    except Exception as e:
        logger.error(f"Health check error: {e}")
        raise HTTPException(status_code=500, detail="Health check failed")


@app.get("/stats")
async def get_stats():
    """Get gateway statistics"""
    try:
        return {
            "cache": get_cache_stats(),
            "model": get_model_info(),
            "embeddings": get_embedding_info(),
            "rate_limit": {
                "max_requests_per_minute": MAX_REQUESTS_PER_MINUTE,
                "current_window_requests": len(request_times)
            }
        }
    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        raise HTTPException(status_code=500, detail="Failed to get statistics")


@app.post("/cache/clear")
async def clear_cache_endpoint():
    """
    Clear all cache entries.
    
    WARNING: This will delete all cached responses.
    """
    logger.warning("Cache clear requested")
    try:
        success = clear_cache()
        return {
            "status": "success" if success else "failed",
            "message": "Cache cleared" if success else "Failed to clear cache"
        }
    except Exception as e:
        logger.error(f"Error clearing cache: {e}")
        raise HTTPException(status_code=500, detail="Failed to clear cache")


@app.get("/embeddings/info")
async def embeddings_info():
    """Get embedding model information"""
    return get_embedding_info()


@app.get("/models/info")
async def models_info():
    """Get LLM model information"""
    return get_model_info()


@app.get("/")
async def root():
    """Root endpoint - returns API documentation link"""
    return {
        "name": "LLM Inference Gateway",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "stats": "/stats"
    }


# ============================================================================
# Startup & Shutdown
# ============================================================================

@app.on_event("startup")
async def startup_event():
    """Initialize on startup"""
    logger.info("Starting LLM Gateway...")
    logger.info(f"Rate limit: {MAX_REQUESTS_PER_MINUTE} requests/minute")
    logger.info(f"Max prompt length: {MAX_PROMPT_LENGTH} characters")
    logger.info("Gateway startup complete")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down LLM Gateway...")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)