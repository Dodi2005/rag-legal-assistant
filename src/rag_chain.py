"""
RAG Chain for the Legal AI Assistant.
Classic retrieval-augmented generation using LangChain LCEL.
"""

import time
from typing import List, Optional
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from src.config import get_llm, DEFAULT_GENERATOR_LLM
from src.prompts import LEGAL_SYSTEM_PROMPT, RAG_PROMPT_TEMPLATE, FEW_SHOT_EXAMPLES


def format_docs(docs: List[Document]) -> str:
    """Format retrieved documents into a string with source citations."""
    formatted = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "Unknown")
        doc_type = doc.metadata.get("doc_type", "unknown")
        chunk_idx = doc.metadata.get("chunk_index", "?")
        formatted.append(
            f"--- Document {i} [Source: {source} | Type: {doc_type} | Chunk: {chunk_idx}] ---\n"
            f"{doc.page_content}\n"
        )
    return "\n".join(formatted)


def create_rag_chain(retriever, model_key: str = DEFAULT_GENERATOR_LLM):
    """
    Create a basic RAG chain using LangChain LCEL.

    Args:
        retriever: A LangChain retriever (from FAISS vector store).
        model_key: The model key from config.MODELS to use.

    Returns:
        A runnable chain that takes a question string and returns an answer.
    """
    llm = get_llm(model_key)

    prompt = ChatPromptTemplate.from_messages([
        ("system", LEGAL_SYSTEM_PROMPT),
        ("human", RAG_PROMPT_TEMPLATE),
    ])

    chain = (
        RunnableParallel(
            context=retriever | format_docs,
            question=RunnablePassthrough(),
            few_shot=lambda _: FEW_SHOT_EXAMPLES,
        )
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain


def create_multi_retriever_chain(
    case_law_retriever,
    contracts_retriever,
    model_key: str = DEFAULT_GENERATOR_LLM,
):
    """
    Create a RAG chain that searches BOTH case law and contracts stores.
    Merges results before passing to the LLM.
    """
    llm = get_llm(model_key)

    prompt = ChatPromptTemplate.from_messages([
        ("system", LEGAL_SYSTEM_PROMPT),
        ("human", RAG_PROMPT_TEMPLATE),
    ])

    def retrieve_from_both(question: str) -> str:
        """Retrieve from both stores and merge results."""
        case_docs = case_law_retriever.invoke(question)
        contract_docs = contracts_retriever.invoke(question)
        all_docs = case_docs + contract_docs
        return format_docs(all_docs)

    chain = (
        RunnableParallel(
            context=lambda x: retrieve_from_both(x),
            question=RunnablePassthrough(),
            few_shot=lambda _: FEW_SHOT_EXAMPLES,
        )
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain


def query_with_metrics(chain, question: str) -> dict:
    """
    Run a query and capture metrics (latency, response).
    Returns dict with 'answer', 'latency_seconds'.
    """
    start = time.time()
    answer = chain.invoke(question)
    latency = time.time() - start

    return {
        "question": question,
        "answer": answer,
        "latency_seconds": round(latency, 3),
    }
