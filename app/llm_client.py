import os
import logging
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# Load environment variables with validation
HF_API_KEY = os.getenv("HF_API_KEY")
if not HF_API_KEY:
    raise ValueError(
        "HF_API_KEY environment variable not set. "
        "Please set it before starting the service."
    )

# Configuration
API_URL = os.getenv(
    "HF_API_URL",
    "https://router.huggingface.co/v1/chat/completions"
)
MODEL = os.getenv("HF_MODEL", "meta-llama/Meta-Llama-3-8B-Instruct")
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", 0.2))
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", 150))
REQUEST_TIMEOUT = int(os.getenv("LLM_REQUEST_TIMEOUT", 30))

HEADERS = {
    "Authorization": f"Bearer {HF_API_KEY}",
    "Content-Type": "application/json"
}

SYSTEM_PROMPT = """You are a helpful API response generator.
Rules:
- Respond in plain text only
- No markdown, no headings, no bullet points
- Be concise (2-4 sentences max)
- Do not add examples unless asked
- Do not add special formatting
- Answer directly and clearly"""

# Create session with retry strategy for robustness
session = requests.Session()
retry_strategy = Retry(
    total=3,
    backoff_factor=1,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["POST"]
)
adapter = HTTPAdapter(max_retries=retry_strategy)
session.mount("https://", adapter)
session.mount("http://", adapter)

logger.info(f"LLM Gateway configured: Model={MODEL}, Timeout={REQUEST_TIMEOUT}s")


def call_llm(prompt: str) -> str:
    """
    Call the HuggingFace LLM API with the given prompt.
    
    Args:
        prompt: The user's prompt
        
    Returns:
        Cleaned response text
        
    Raises:
        RuntimeError: If API call fails after retries
    """
    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty")
    
    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS
    }
    
    try:
        logger.debug(f"Calling LLM API with prompt: {prompt[:100]}...")
        
        response = session.post(
            API_URL,
            headers=HEADERS,
            json=payload,
            timeout=REQUEST_TIMEOUT
        )
        response.raise_for_status()
        
        # Extract response content
        try:
            response_json = response.json()
            response_text = response_json["choices"][0]["message"]["content"]
            cleaned = clean_response(response_text)
            
            logger.debug(f"LLM response: {cleaned[:100]}...")
            return cleaned
        except (KeyError, IndexError, TypeError) as e:
            logger.error(f"Failed to parse LLM response: {e}")
            logger.error(f"Response content: {response.text}")
            raise RuntimeError(
                f"Invalid LLM response format: {e}. "
                f"Check HuggingFace API and model availability."
            )
    
    except requests.exceptions.Timeout as e:
        logger.error(f"LLM API request timeout after {REQUEST_TIMEOUT}s: {e}")
        raise RuntimeError(
            f"LLM API timeout: The model took too long to respond. "
            f"Try again or increase LLM_REQUEST_TIMEOUT."
        )
    
    except requests.exceptions.ConnectionError as e:
        logger.error(f"Failed to connect to LLM API: {e}")
        raise RuntimeError(
            f"Cannot connect to LLM API: {API_URL}. "
            f"Check your internet connection and HF_API_URL configuration."
        )
    
    except requests.exceptions.HTTPError as e:
        if response.status_code == 401:
            logger.error("Invalid HF_API_KEY")
            raise RuntimeError(
                "Authentication failed: Invalid HF_API_KEY. "
                "Please check your API key."
            )
        elif response.status_code == 429:
            logger.error("HuggingFace API rate limit exceeded")
            raise RuntimeError(
                "Rate limit exceeded. The HuggingFace API is busy. "
                "Please try again in a few moments."
            )
        elif response.status_code >= 500:
            logger.error(f"HuggingFace API server error: {response.status_code}")
            raise RuntimeError(
                f"HuggingFace API server error ({response.status_code}). "
                f"Try again later."
            )
        else:
            logger.error(f"HuggingFace API error: {response.status_code} - {response.text}")
            raise RuntimeError(
                f"LLM API error: {response.status_code}. "
                f"Details: {response.text[:200]}"
            )
    
    except requests.exceptions.RequestException as e:
        logger.error(f"Unexpected LLM API error: {e}")
        raise RuntimeError(f"LLM API request failed: {str(e)}")


def clean_response(text: str) -> str:
    """
    Clean LLM response by removing markdown formatting.
    
    Args:
        text: Raw LLM response text
        
    Returns:
        Cleaned plain text response
    """
    if not text:
        return ""
    
    try:
        lines = text.splitlines()
        
        # Remove lines that start with markdown/special formatting
        cleaned_lines = []
        for line in lines:
            stripped = line.strip()
            
            # Skip empty lines at start/end, but keep internal ones
            if not stripped:
                if cleaned_lines:  # Only add if we have content
                    continue
                else:
                    continue
            
            # Skip markdown headers, bold, italic, code blocks, lists
            if any(stripped.startswith(prefix) for prefix in [
                "#", "**", "__", "*", "-", "```", "---", "===", "> "
            ]):
                continue
            
            # Skip numbered lists
            if stripped and stripped[0].isdigit() and ". " in stripped[:5]:
                continue
            
            cleaned_lines.append(stripped)
        
        # Join lines and clean up extra whitespace
        result = " ".join(cleaned_lines)
        result = " ".join(result.split())  # Normalize whitespace
        
        return result
    except Exception as e:
        logger.warning(f"Error cleaning response: {e}")
        return text.strip()


def get_model_info():
    """Get information about the configured model"""
    return {
        "model": MODEL,
        "api_url": API_URL,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "timeout_seconds": REQUEST_TIMEOUT
    }