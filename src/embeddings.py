"""
Embedding module for the Legal AI Assistant.
Supports Google text-embedding-004 (primary) and HuggingFace BAAI/bge-base (local free).
"""

from src.config import get_embeddings, DEFAULT_EMBEDDING


def get_google_embeddings():
    """Get Google text-embedding-004 embeddings."""
    return get_embeddings("google")


def get_huggingface_embeddings():
    """Get HuggingFace BAAI/bge-base-en-v1.5 embeddings (runs locally, free)."""
    return get_embeddings("huggingface")


def compare_embeddings(text: str):
    """
    Compare embeddings from different providers for the same text.
    Useful for Phase 2 model comparison.
    """
    results = {}

    # Google embeddings
    try:
        google_emb = get_google_embeddings()
        google_vec = google_emb.embed_query(text)
        results["google"] = {
            "dimensions": len(google_vec),
            "first_5": google_vec[:5],
            "provider": "Google text-embedding-004",
        }
    except Exception as e:
        results["google"] = {"error": str(e)}

    # HuggingFace embeddings
    try:
        hf_emb = get_huggingface_embeddings()
        hf_vec = hf_emb.embed_query(text)
        results["huggingface"] = {
            "dimensions": len(hf_vec),
            "first_5": hf_vec[:5],
            "provider": "BAAI/bge-base-en-v1.5",
        }
    except Exception as e:
        results["huggingface"] = {"error": str(e)}

    return results
