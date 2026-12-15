import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

load_dotenv(Path(__file__).resolve().parents[2] / ".env")


def get_llm() -> BaseChatModel:
    """Create the configured OpenAI-compatible chat model."""
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("TAPSAGE_API_KEY")
    if not api_key:
        raise ValueError("Set OPENAI_API_KEY or TAPSAGE_API_KEY in the environment")

    return ChatOpenAI(
        api_key=api_key,
        base_url=os.getenv("OPENAI_BASE_URL") or None,
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0,
    )
