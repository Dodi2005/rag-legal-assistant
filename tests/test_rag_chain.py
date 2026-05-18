"""
Tests for the RAG chain and pipeline components.
"""
import sys
import os
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def test_document_loader_loads_case_law():
    """Test that case law documents are loaded correctly."""
    from src.document_loader import load_directory
    from src.config import CASE_LAW_DIR

    docs = load_directory(CASE_LAW_DIR, doc_type="case_law")
    assert len(docs) == 10, f"Expected 10 case law docs, got {len(docs)}"
    assert all(d.metadata["doc_type"] == "case_law" for d in docs)


def test_document_loader_loads_contracts():
    """Test that contract documents are loaded correctly."""
    from src.document_loader import load_directory
    from src.config import CONTRACTS_DIR

    docs = load_directory(CONTRACTS_DIR, doc_type="contract")
    assert len(docs) == 10, f"Expected 10 contract docs, got {len(docs)}"
    assert all(d.metadata["doc_type"] == "contract" for d in docs)


def test_text_splitter_creates_chunks():
    """Test that documents are split into chunks with metadata."""
    from src.document_loader import load_directory
    from src.text_splitter import split_documents
    from src.config import CASE_LAW_DIR

    docs = load_directory(CASE_LAW_DIR, doc_type="case_law")
    chunks = split_documents(docs)
    assert len(chunks) > len(docs), "Should create more chunks than documents"
    assert all("chunk_index" in c.metadata for c in chunks)
    assert all("source" in c.metadata for c in chunks)


def test_prompts_are_defined():
    """Test that all prompt templates are non-empty strings."""
    from src.prompts import (
        LEGAL_SYSTEM_PROMPT, FEW_SHOT_EXAMPLES,
        COT_LEGAL_PROMPT, RAG_PROMPT_TEMPLATE,
        GRADER_PROMPT, DEFENSIVE_PROMPT,
    )

    assert len(LEGAL_SYSTEM_PROMPT) > 100
    assert len(FEW_SHOT_EXAMPLES) > 100
    assert "{question}" in COT_LEGAL_PROMPT
    assert "{context}" in RAG_PROMPT_TEMPLATE
    assert "{document}" in GRADER_PROMPT
    assert len(DEFENSIVE_PROMPT) > 50


def test_config_models_defined():
    """Test that model configurations are properly defined."""
    from src.config import MODELS, EMBEDDING_MODEL

    assert "gemini-3-flash-preview" in MODELS
    assert EMBEDDING_MODEL == "gemini-embedding-001"


def test_evaluation_scenarios():
    """Test that all 10 evaluation scenarios are defined."""
    from src.evaluation import TEST_SCENARIOS

    assert len(TEST_SCENARIOS) == 10
    for s in TEST_SCENARIOS:
        assert "id" in s
        assert "query" in s
        assert "expected_topics" in s
        assert len(s["expected_topics"]) > 0


def test_format_docs():
    """Test document formatting for RAG context."""
    from langchain_core.documents import Document
    from src.rag_chain import format_docs

    docs = [
        Document(
            page_content="Test content",
            metadata={"source": "test.txt", "doc_type": "case_law", "chunk_index": 0}
        )
    ]
    formatted = format_docs(docs)
    assert "test.txt" in formatted
    assert "Test content" in formatted
    assert "case_law" in formatted
