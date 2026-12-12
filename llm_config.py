"""
LLM configuration for the Private Cloud Modernization Strategy Comparison Engine.

Resolves GROQ_API_KEY seamlessly across:
1. Environment variables / local .env file
2. Streamlit secrets (.streamlit/secrets.toml locally or Streamlit Cloud Secrets)

Always targets Groq's openai/gpt-oss-120b model as requested.
"""

from __future__ import annotations

import os
import sys
import httpx
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"), override=False)

GROQ_MODEL = "openai/gpt-oss-120b"


def _build_http_client() -> httpx.Client | None:
    """Prefer IPv4 on Windows to avoid 10-30s IPv6 DNS/socket fallback delays."""
    if sys.platform.startswith("win"):
        try:
            return httpx.Client(transport=httpx.HTTPTransport(local_address="0.0.0.0"), timeout=45.0)
        except Exception:
            return None
    return None


def resolve_groq_api_key() -> str:
    """Return the Groq API key from env or Streamlit secrets, or empty string."""
    key = os.getenv("GROQ_API_KEY", "").strip()
    if key:
        return key

    try:
        import streamlit as st

        if hasattr(st, "secrets") and "GROQ_API_KEY" in st.secrets:
            secret_val = str(st.secrets["GROQ_API_KEY"]).strip()
            if secret_val:
                os.environ["GROQ_API_KEY"] = secret_val
                return secret_val
    except Exception:
        pass

    return ""


def get_groq_model(
    temperature: float = 0.0,
    max_tokens: int = 900,
    reasoning_effort: str = "low",
) -> ChatGroq:
    """
    Create a ChatGroq instance pinned to openai/gpt-oss-120b.

    Groq's gpt-oss-120b includes reasoning tokens in max_tokens, so we add
    headroom (+800) to avoid truncated or empty responses.
    """
    api_key = resolve_groq_api_key()
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not configured. Set it in .streamlit/secrets.toml, "
            ".env, or Streamlit Community Cloud App Secrets."
        )

    kwargs = dict(
        model=GROQ_MODEL,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens + 800,
        reasoning_effort=reasoning_effort,
        max_retries=8,
    )
    http_client = _build_http_client()
    if http_client is not None:
        kwargs["http_client"] = http_client
    return ChatGroq(**kwargs)
