import redis
import json
import os
import hashlib
import logging
import numpy as np
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# Configuration with defaults
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
CACHE_TTL = int(os.getenv("CACHE_TTL", 3600))  # 1 hour default
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", 0.75))

# Lazy-loaded Redis client - will connect on first use
redis_client = None
_redis_initialized = False
_redis_failed = False


def _get_redis_client():
    """Lazy initialize Redis connection on first use"""
    global redis_client, _redis_initialized, _redis_failed
    
    if _redis_initialized:
        return redis_client
    
    if _redis_failed:
        return None
    
    try:
        logger.info(f"Attempting Redis connection to {REDIS_HOST}:{REDIS_PORT}...")
        
        redis_client = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            decode_responses=True,
            socket_connect_timeout=5,
            socket_keepalive=True,
            health_check_interval=30,
            retry_on_timeout=True,
            max_connections=10
        )
        
        # Test connection
        redis_client.ping()
        logger.info(f"Redis connection established: {REDIS_HOST}:{REDIS_PORT}")
        _redis_initialized = True
        return redis_client
    except redis.ConnectionError as e:
        logger.error(f"Failed to connect to Redis: {e}")
        _redis_failed = True
        _redis_initialized = True
        return None
    except Exception as e:
        logger.error(f"Unexpected error initializing Redis: {e}")
        _redis_failed = True
        _redis_initialized = True
        return None


def cosine_similarity(a, b):
    """Calculate cosine similarity between two vectors"""
    try:
        a = np.array(a)
        b = np.array(b)
        
        # Handle zero vectors
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
        
        return float(np.dot(a, b) / (norm_a * norm_b))
    except Exception as e:
        logger.error(f"Error calculating cosine similarity: {e}")
        return 0.0


def _get_cache_key(query: str) -> str:
    """
    Generate cache key from query hash.
    This prevents:
    - Key injection attacks
    - Excessive memory usage from long queries
    - Duplicate entries with different cases
    """
    query_hash = hashlib.md5(query.strip().lower().encode()).hexdigest()
    return f"cache:{query_hash}"


def get_cached_response(query_embedding):
    """
    Retrieve cached response by semantic similarity.
    Returns cached response if similarity exceeds threshold, None otherwise.
    """
    client = _get_redis_client()
    if client is None:
        return None
    
    try:
        # Iterate through all cache entries
        for key in client.scan_iter("cache:*", count=100):
            try:
                data = json.loads(client.get(key))
                similarity = cosine_similarity(query_embedding, data["embedding"])
                
                if similarity > SIMILARITY_THRESHOLD:
                    logger.info(
                        f"Cache hit with similarity {similarity:.2%} "
                        f"for query: {data.get('original_query', 'unknown')}"
                    )
                    return data["response"]
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                logger.warning(f"Corrupted cache entry {key}: {e}")
                continue
        
        return None
    except Exception as e:
        logger.error(f"Error retrieving cached response: {e}")
        return None


def set_cache(query: str, embedding, response):
    """
    Store query response with embedding in Redis cache.
    Automatically expires after CACHE_TTL seconds.
    """
    client = _get_redis_client()
    if client is None:
        return
    
    try:
        cache_key = _get_cache_key(query)
        cache_data = {
            "embedding": embedding,
            "response": response,
            "original_query": query,  # For debugging/logging
            "timestamp": str(np.datetime64('now'))
        }
        
        # Store with TTL
        client.set(
            cache_key,
            json.dumps(cache_data),
            ex=CACHE_TTL
        )
        logger.debug(f"Cached response for query: {query[:50]}...")
    except Exception as e:
        logger.error(f"Error setting cache: {e}")
        # Don't raise - caching failure shouldn't break the service


def clear_cache():
    """Clear all cache entries (useful for testing/maintenance)"""
    client = _get_redis_client()
    if client is None:
        return False
    
    try:
        deleted = 0
        for key in client.scan_iter("cache:*"):
            deleted += client.delete(key)
        logger.info(f"Cleared {deleted} cache entries")
        return True
    except Exception as e:
        logger.error(f"Error clearing cache: {e}")
        return False


def get_cache_stats():
    """Get cache statistics for monitoring"""
    client = _get_redis_client()
    if client is None:
        return {"status": "redis_unavailable"}
    
    try:
        count = len(list(client.scan_iter("cache:*")))
        return {
            "status": "ok",
            "cached_entries": count,
            "similarity_threshold": SIMILARITY_THRESHOLD,
            "cache_ttl_seconds": CACHE_TTL
        }
    except Exception as e:
        logger.error(f"Error getting cache stats: {e}")
        return {"status": "error", "error": str(e)}