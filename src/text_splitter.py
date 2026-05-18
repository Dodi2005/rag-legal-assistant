"""
Text splitter for legal documents.
Uses RecursiveCharacterTextSplitter with legal-aware separators.
"""

from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import CHUNK_SIZE, CHUNK_OVERLAP


def get_legal_text_splitter(
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> RecursiveCharacterTextSplitter:
    """
    Create a text splitter optimized for legal documents.
    Uses separators that respect legal document structure (sections, articles, clauses).
    """
    # Legal documents have specific structural markers
    legal_separators = [
        "\n\n\n",          # Major section breaks
        "\n\n",            # Paragraph breaks
        "\nARTICLE ",      # Contract articles
        "\nSection ",      # Contract sections
        "\nClause ",       # Contract clauses
        "\nWHEREAS ",      # Contract recitals
        "\nORDERED ",      # Court orders
        "\nHELD: ",        # Court holdings
        "\n",              # Line breaks
        ". ",              # Sentences
        " ",               # Words
    ]

    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=legal_separators,
        length_function=len,
        is_separator_regex=False,
    )


def split_documents(
    documents: List[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Document]:
    """
    Split documents into chunks while preserving metadata.
    Adds chunk_index to metadata for tracking.
    """
    splitter = get_legal_text_splitter(chunk_size, chunk_overlap)
    chunks = splitter.split_documents(documents)

    # Add chunk index to metadata
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i

    print(f"✂️  Split {len(documents)} document(s) into {len(chunks)} chunk(s)")
    return chunks
