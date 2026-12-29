import logging
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

logger = logging.getLogger(__name__)

DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"
LLM_TIMEOUT_SECONDS = 15
LLM_MAX_RETRIES = 1

FALLBACK_NOT_CONFIGURED = (
    "AI explanation is currently unavailable because the LLM service is not configured."
)
FALLBACK_RATE_LIMITED = (
    "AI explanation is temporarily unavailable due to rate limits. Please try again shortly."
)
FALLBACK_UNAVAILABLE = (
    "AI explanation is temporarily unavailable for this recommendation."
)

_cached_llm = None
_cached_config = None


def _get_groq_config():
    """Read Groq configuration from environment variables."""

    api_key = (os.getenv("GROQ_API_KEY") or "").strip()
    model_name = (os.getenv("GROQ_MODEL") or "").strip() or DEFAULT_GROQ_MODEL
    return api_key, model_name


def _get_llm():
    """Lazily initialize and cache the ChatGroq client without failing on import."""

    global _cached_llm, _cached_config

    api_key, model_name = _get_groq_config()
    if not api_key:
        logger.warning("GROQ_API_KEY is not set; skipping LLM explanation.")
        return None, api_key, model_name

    current_config = (api_key, model_name)
    if _cached_llm is None or _cached_config != current_config:
        _cached_llm = ChatGroq(
            model=model_name,
            api_key=api_key,
            temperature=0.3,
            timeout=LLM_TIMEOUT_SECONDS,
            max_retries=LLM_MAX_RETRIES,
        )
        _cached_config = current_config

    return _cached_llm, api_key, model_name


def _sanitize_error_message(exc, api_key=""):
    """Ensure API key material can never leak into logs or error text."""

    message = str(exc)
    if api_key:
        message = message.replace(api_key, "[REDACTED]")
    return message


def _extract_text(content):
    """Safely extract plain text from an LLM response content payload."""

    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return " ".join(parts)
    return str(content) if content is not None else ""


def _strip_thinking_tags(text):
    """Remove <think>...</think> reasoning blocks if present."""

    if "<think>" in text:
        if "</think>" in text:
            return text.split("</think>", 1)[1].strip()
        return text.split("<think>", 1)[0].strip()
    return text.strip()


def _is_rate_limit_error(exc):
    """Detect rate-limit errors across Groq / httpx exception variants."""

    status_code = getattr(exc, "status_code", None)
    if status_code == 429:
        return True
    name = type(exc).__name__.lower()
    if "ratelimit" in name:
        return True
    msg = str(exc).lower()
    return "rate limit" in msg or "rate_limit" in msg or "429" in msg


def generate_explanation(
    user_interests,
    recommended_interests,
    similarity,
    interest_overlap,
    age_difference,
    same_country
):
    prompt = f"""
You are a recommendation assistant.

Explain why the recommended user is a good match.

User interests:
{user_interests}

Recommended user interests:
{recommended_interests}

Semantic similarity: {similarity:.2f}
Common interests: {interest_overlap}
Age difference: {age_difference}
Same country: {same_country}

Give a short, natural explanation in 2-3 sentences.
Do not mention internal model names or technical implementation details.
"""

    api_key = ""
    try:
        llm, api_key, model_name = _get_llm()
        if llm is None:
            return FALLBACK_NOT_CONFIGURED

        response = llm.invoke(prompt)
        raw_text = _extract_text(getattr(response, "content", ""))
        answer = _strip_thinking_tags(raw_text)
        if not answer:
            logger.warning("LLM returned empty explanation for model %s.", model_name)
            return FALLBACK_UNAVAILABLE
        return answer
    except Exception as exc:
        safe_msg = _sanitize_error_message(exc, api_key)
        if _is_rate_limit_error(exc):
            logger.warning("Groq API rate limit hit (%s): %s", type(exc).__name__, safe_msg)
            return FALLBACK_RATE_LIMITED
        logger.warning("Groq API explanation failed (%s): %s", type(exc).__name__, safe_msg)
        return FALLBACK_UNAVAILABLE


if __name__ == "__main__":
    result = generate_explanation(
        user_interests="Fashion Movies Books",
        recommended_interests="Fashion Movies Books",
        similarity=0.984134,
        interest_overlap=3,
        age_difference=4,
        same_country=0
    )

    print("LLM Explanation:")
    print(result)