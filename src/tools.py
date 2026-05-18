"""
Agent tools for the Legal AI Assistant.
These are the tools the LangGraph agent can call during reasoning.
"""

from typing import Optional
from langchain_core.tools import tool
from src.config import (
    get_llm, get_embeddings,
    CASE_LAW_INDEX, CONTRACTS_INDEX,
    DEFAULT_EMBEDDING, DEFAULT_GENERATOR_LLM,
    RETRIEVAL_K, RETRIEVAL_FETCH_K,
)
from src.vector_store import load_vector_store, get_retriever
from src.rag_chain import format_docs


# ---------------------------------------------------------------------------
# Lazy-loaded vector stores (initialized on first tool call)
# ---------------------------------------------------------------------------
_case_law_store = None
_contracts_store = None


def _get_case_law_store():
    global _case_law_store
    if _case_law_store is None:
        _case_law_store = load_vector_store(CASE_LAW_INDEX, DEFAULT_EMBEDDING)
    return _case_law_store


def _get_contracts_store():
    global _contracts_store
    if _contracts_store is None:
        _contracts_store = load_vector_store(CONTRACTS_INDEX, DEFAULT_EMBEDDING)
    return _contracts_store


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@tool
def search_case_law(query: str) -> str:
    """Search the case law database for court judgments, precedents, opinions, and legal
    summaries relevant to the query. Use this when the question involves litigation,
    court decisions, legal doctrines, or statutory interpretation."""
    store = _get_case_law_store()
    if store is None:
        return "Error: Case law vector store not available. Run ingestion first."

    retriever = get_retriever(store, k=RETRIEVAL_K, fetch_k=RETRIEVAL_FETCH_K)
    docs = retriever.invoke(query)
    return format_docs(docs)


@tool
def search_contracts(query: str) -> str:
    """Search the contracts database for NDAs, vendor agreements, employment contracts,
    and other legal agreements. Use this when the question involves contract clauses,
    terms, obligations, or commercial agreements."""
    store = _get_contracts_store()
    if store is None:
        return "Error: Contracts vector store not available. Run ingestion first."

    retriever = get_retriever(store, k=RETRIEVAL_K, fetch_k=RETRIEVAL_FETCH_K)
    docs = retriever.invoke(query)
    return format_docs(docs)


@tool
def search_all_legal_documents(query: str) -> str:
    """Search BOTH case law and contracts databases simultaneously. Use this when the
    question could relate to both litigation and contractual matters, or when you're
    unsure which database to search."""
    case_results = search_case_law.invoke(query)
    contract_results = search_contracts.invoke(query)
    return (
        "=== CASE LAW RESULTS ===\n" + case_results +
        "\n\n=== CONTRACT RESULTS ===\n" + contract_results
    )


@tool
def summarize_document(text: str) -> str:
    """Summarize a long legal document or set of retrieved chunks into a concise
    overview. Use this when you have too much context and need to condense it
    before answering the user."""
    llm = get_llm(DEFAULT_GENERATOR_LLM)
    prompt = (
        "You are a legal document summarizer. Provide a concise, accurate summary "
        "of the following legal text. Preserve key legal concepts, parties, holdings, "
        "and clauses. Do NOT add information not present in the text.\n\n"
        f"TEXT TO SUMMARIZE:\n{text}\n\n"
        "SUMMARY:"
    )
    response = llm.invoke(prompt)
    return response.content


@tool
def draft_clause(context: str, clause_type: str) -> str:
    """Draft a legal clause based on the provided context and analysis. Use this
    after analyzing the legal question to suggest contract language or legal provisions.
    clause_type should describe what kind of clause (e.g., 'force majeure',
    'non-compete', 'indemnification')."""
    llm = get_llm(DEFAULT_GENERATOR_LLM)
    prompt = (
        "You are a legal drafting assistant. Based on the context below, draft a "
        f"well-structured {clause_type} clause. Include standard legal language, "
        "define key terms, and ensure the clause is balanced and enforceable.\n\n"
        "IMPORTANT: This is AI-generated drafting assistance only. All clauses "
        "must be reviewed by a licensed attorney.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"Draft a {clause_type} clause:"
    )
    response = llm.invoke(prompt)
    return response.content


# List of all tools for the agent
ALL_TOOLS = [
    search_case_law,
    search_contracts,
    search_all_legal_documents,
    summarize_document,
    draft_clause,
]
