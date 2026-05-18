"""
FAISS Vector Store management for the Legal AI Assistant.
Handles creation, persistence, and retrieval for case_law and contracts indexes.
"""

import os
from typing import List, Optional
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from src.config import (
    CASE_LAW_INDEX, CONTRACTS_INDEX,
    RETRIEVAL_K, RETRIEVAL_FETCH_K,
    get_embeddings, DEFAULT_EMBEDDING,
)


def create_vector_store(
    documents: List[Document],
    embedding_provider: str = DEFAULT_EMBEDDING,
) -> FAISS:
    """Create a FAISS vector store from documents."""
    embeddings = get_embeddings(embedding_provider)
    vector_store = FAISS.from_documents(documents, embeddings)
    return vector_store


def save_vector_store(vector_store: FAISS, path: str):
    """Save a FAISS vector store to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    vector_store.save_local(path)
    print(f"💾 Saved vector store to {path}")


def load_vector_store(
    path: str,
    embedding_provider: str = DEFAULT_EMBEDDING,
) -> Optional[FAISS]:
    """Load a FAISS vector store from disk. Returns None if not found."""
    if not os.path.exists(path):
        print(f"⚠️  Vector store not found at {path}")
        return None

    embeddings = get_embeddings(embedding_provider)
    vector_store = FAISS.load_local(
        path, embeddings, allow_dangerous_deserialization=True
    )
    print(f"✅ Loaded vector store from {path}")
    return vector_store


def build_and_save_indexes(
    case_law_chunks: List[Document],
    contract_chunks: List[Document],
    embedding_provider: str = DEFAULT_EMBEDDING,
):
    """Build and persist both vector store indexes."""

    print("\n🔨 Building case law vector store...")
    case_law_store = create_vector_store(case_law_chunks, embedding_provider)
    save_vector_store(case_law_store, CASE_LAW_INDEX)

    print("\n🔨 Building contracts vector store...")
    contracts_store = create_vector_store(contract_chunks, embedding_provider)
    save_vector_store(contracts_store, CONTRACTS_INDEX)

    return case_law_store, contracts_store


def get_retriever(
    vector_store: FAISS,
    k: int = RETRIEVAL_K,
    fetch_k: int = RETRIEVAL_FETCH_K,
    search_type: str = "mmr",
):
    """
    Create a retriever from a vector store.
    Uses MMR (Maximum Marginal Relevance) by default for diverse results.
    """
    return vector_store.as_retriever(
        search_type=search_type,
        search_kwargs={
            "k": k,
            "fetch_k": fetch_k,
        },
    )


def load_or_build_stores(
    case_law_chunks: Optional[List[Document]] = None,
    contract_chunks: Optional[List[Document]] = None,
    embedding_provider: str = DEFAULT_EMBEDDING,
    force_rebuild: bool = False,
):
    """
    Load existing vector stores or build from chunks if not found.
    Returns (case_law_store, contracts_store).
    """
    case_law_store = None
    contracts_store = None

    if not force_rebuild:
        case_law_store = load_vector_store(CASE_LAW_INDEX, embedding_provider)
        contracts_store = load_vector_store(CONTRACTS_INDEX, embedding_provider)

    if case_law_store is None or contracts_store is None:
        if case_law_chunks is None or contract_chunks is None:
            raise ValueError(
                "Vector stores not found on disk and no chunks provided to build them. "
                "Run the ingestion pipeline first."
            )
        case_law_store, contracts_store = build_and_save_indexes(
            case_law_chunks, contract_chunks, embedding_provider
        )

    return case_law_store, contracts_store
