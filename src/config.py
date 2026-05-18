"""
Configuration module for the Legal AI Assistant.
Uses the google.genai SDK directly (same as apicheck.py).
Models: gemini-3-flash-preview (LLM) + gemini-embedding-001 (embeddings).
Only requires a GOOGLE_API_KEY.
"""

import os
import time
from typing import Any, List, Optional
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# API Keys
# ---------------------------------------------------------------------------
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")

# ---------------------------------------------------------------------------
# Google GenAI Client (singleton)
# ---------------------------------------------------------------------------
_client = None

def get_client():
    """Get or create the google.genai Client singleton."""
    global _client
    if _client is None:
        from google import genai
        _client = genai.Client(api_key=GOOGLE_API_KEY)
    return _client

# ---------------------------------------------------------------------------
# Model Configuration
# ---------------------------------------------------------------------------
LLM_MODEL = "models/gemini-3-flash-preview"
EMBEDDING_MODEL = "gemini-embedding-001"

# Cost estimates (approximate for Gemini Flash tier)
COST_PER_1M_INPUT = 0.10
COST_PER_1M_OUTPUT = 0.40

# ---------------------------------------------------------------------------
# RAG Configuration
# ---------------------------------------------------------------------------
CHUNK_SIZE = 1600
CHUNK_OVERLAP = 100
RETRIEVAL_K = 3
RETRIEVAL_FETCH_K = 20

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
CASE_LAW_DIR = os.path.join(DATA_DIR, "case_law")
CONTRACTS_DIR = os.path.join(DATA_DIR, "contracts")
VECTORSTORE_DIR = os.path.join(PROJECT_ROOT, "vectorstores")
CASE_LAW_INDEX = os.path.join(VECTORSTORE_DIR, "case_law_index")
CONTRACTS_INDEX = os.path.join(VECTORSTORE_DIR, "contracts_index")


# ---------------------------------------------------------------------------
# LangChain-compatible LLM wrapper using google.genai
# ---------------------------------------------------------------------------
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatResult, ChatGeneration


class GeminiChat(BaseChatModel):
    """LangChain-compatible wrapper around google.genai for chat completions."""

    model_name: str = LLM_MODEL
    temperature: float = 0.0

    @property
    def _llm_type(self) -> str:
        return "google-genai-chat"

    def _generate(self, messages: List[BaseMessage], stop=None, **kwargs) -> ChatResult:
        client = get_client()

        # Convert LangChain messages to a single prompt string
        parts = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                parts.append(f"System Instructions: {msg.content}\n")
            elif isinstance(msg, HumanMessage):
                parts.append(f"User: {msg.content}\n")
            elif isinstance(msg, AIMessage):
                parts.append(f"Assistant: {msg.content}\n")
            else:
                parts.append(f"{msg.content}\n")

        prompt = "\n".join(parts)

        from google.genai import types
        response = client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=self.temperature,
            ),
        )

        text = response.text or ""
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


# ---------------------------------------------------------------------------
# LangChain-compatible Embeddings wrapper using google.genai
# ---------------------------------------------------------------------------
from langchain_core.embeddings import Embeddings


class GeminiEmbeddings(Embeddings):
    """LangChain-compatible wrapper around google.genai for embeddings."""

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        self.model_name = model_name

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        client = get_client()
        results = []
        # Process in larger batches using list contents to reduce total API calls
        batch_size = 50
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            response = client.models.embed_content(
                model=self.model_name,
                contents=batch,
            )
            for emb in response.embeddings:
                results.append(emb.values)
            if i + batch_size < len(texts):
                time.sleep(0.6)  # Delay between batches to respect rate limits
        return results

    def embed_query(self, text: str) -> List[float]:
        client = get_client()
        response = client.models.embed_content(
            model=self.model_name,
            contents=text,
        )
        return response.embeddings[0].values


# ---------------------------------------------------------------------------
# Factory Functions
# ---------------------------------------------------------------------------

def get_llm(model_key: str | None = None, temperature: float = 0.0):
    """Get an LLM instance. Always returns GeminiChat with gemini-3-flash-preview."""
    return GeminiChat(model_name=LLM_MODEL, temperature=temperature)


def get_embeddings(provider: str | None = None):
    """Get an embeddings instance. Always returns GeminiEmbeddings."""
    if provider == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name="BAAI/bge-base-en-v1.5",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return GeminiEmbeddings(model_name=EMBEDDING_MODEL)


# Keep these for backward compatibility with evaluation.py
MODELS = {
    "gemini-3-flash-preview": {
        "provider": "google",
        "model_name": LLM_MODEL,
        "cost_per_1m_input": COST_PER_1M_INPUT,
        "cost_per_1m_output": COST_PER_1M_OUTPUT,
    },
}
DEFAULT_LLM = "gemini-3-flash-preview"
DEFAULT_GRADER_LLM = "gemini-3-flash-preview"
DEFAULT_GENERATOR_LLM = "gemini-3-flash-preview"
DEFAULT_EVALUATOR_LLM = "gemini-3-flash-preview"
DEFAULT_EMBEDDING = "google"
