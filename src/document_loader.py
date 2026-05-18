"""
Document loader for the Legal AI Assistant.
Handles PDF (via PyMuPDF) and plain text files with metadata extraction.
"""

import os
import glob
from typing import List
from langchain_core.documents import Document


def load_text_file(file_path: str, doc_type: str = "unknown") -> List[Document]:
    """Load a plain text file and return as a LangChain Document with metadata."""
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    metadata = {
        "source": os.path.basename(file_path),
        "file_path": file_path,
        "doc_type": doc_type,
    }
    return [Document(page_content=content, metadata=metadata)]


def load_pdf_file(file_path: str, doc_type: str = "unknown") -> List[Document]:
    """Load a PDF file using PyMuPDF and return as LangChain Documents."""
    import fitz  # PyMuPDF

    docs = []
    pdf = fitz.open(file_path)

    for page_num in range(len(pdf)):
        page = pdf[page_num]
        text = page.get_text("text")
        if text.strip():
            metadata = {
                "source": os.path.basename(file_path),
                "file_path": file_path,
                "doc_type": doc_type,
                "page": page_num + 1,
            }
            docs.append(Document(page_content=text, metadata=metadata))

    pdf.close()
    return docs


def load_directory(directory: str, doc_type: str = "unknown") -> List[Document]:
    """Load all .txt and .pdf files from a directory."""
    all_docs = []

    # Load text files
    for file_path in sorted(glob.glob(os.path.join(directory, "*.txt"))):
        all_docs.extend(load_text_file(file_path, doc_type))

    # Load PDF files
    for file_path in sorted(glob.glob(os.path.join(directory, "*.pdf"))):
        all_docs.extend(load_pdf_file(file_path, doc_type))

    return all_docs


def load_all_documents() -> dict:
    """
    Load all legal documents from both case_law and contracts directories.

    Returns:
        dict with keys 'case_law' and 'contracts', each containing a list of Documents.
    """
    from src.config import CASE_LAW_DIR, CONTRACTS_DIR

    case_law_docs = load_directory(CASE_LAW_DIR, doc_type="case_law")
    contract_docs = load_directory(CONTRACTS_DIR, doc_type="contract")

    print(f"📄 Loaded {len(case_law_docs)} case law document(s)")
    print(f"📄 Loaded {len(contract_docs)} contract document(s)")

    return {
        "case_law": case_law_docs,
        "contracts": contract_docs,
    }
