import logging
from typing import List
import numpy as np

logger = logging.getLogger(__name__)

# Lazy load model to avoid blocking startup
_model = None
_model_name = "all-MiniLM-L6-v2"


def _load_model():
    """Lazy load the embedding model on first use"""
    global _model
    
    if _model is not None:
        return _model
    
    try:
        logger.info(f"Loading embedding model: {_model_name}...")
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(_model_name)
        logger.info("Embedding model loaded successfully")
        return _model
    except ImportError:
        logger.error("sentence_transformers not installed. Install with: pip install sentence-transformers")
        raise RuntimeError("Missing required package: sentence-transformers")
    except Exception as e:
        logger.error(f"Failed to load embedding model: {e}")
        raise RuntimeError(f"Failed to load embedding model: {e}")


def embed(text: str) -> List[float]:
    """
    Generate embedding for the given text.
    
    Args:
        text: Text to embed
        
    Returns:
        List of float values representing the embedding vector
        
    Raises:
        ValueError: If text is empty
        RuntimeError: If model fails to load
    """
    if not text or not text.strip():
        raise ValueError("Text cannot be empty")
    
    try:
        model = _load_model()
        embedding = model.encode(text, normalize_embeddings=True)
        
        # Convert numpy array to list of floats
        result = embedding.tolist()
        
        if not isinstance(result, list):
            raise TypeError(f"Expected list, got {type(result)}")
        
        logger.debug(f"Generated embedding for text: {text[:50]}...")
        return result
    
    except Exception as e:
        logger.error(f"Error generating embedding: {e}")
        raise RuntimeError(f"Failed to generate embedding: {e}")


def get_embedding_info():
    """Get information about the embedding model"""
    return {
        "model": _model_name,
        "dimension": 384,  # all-MiniLM-L6-v2 output dimension
        "description": "Lightweight sentence embedding model optimized for inference"
    }