"""
LangGraph Stateful Legal Agent.
Implements an Agentic RAG pipeline with:
- Query routing and decomposition
- Parallel retrieval from case law and contracts
- Document relevance grading
- Self-correction via query rewriting (max 2 retries)
- Cited answer generation
- Conversation memory
"""

import json
import time
from typing import TypedDict, Annotated, List, Optional, Sequence
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from src.config import get_llm, DEFAULT_GENERATOR_LLM, DEFAULT_GRADER_LLM
from src.prompts import LEGAL_SYSTEM_PROMPT, DEFENSIVE_PROMPT, COT_LEGAL_PROMPT
from src.tools import ALL_TOOLS, search_case_law, search_contracts, search_all_legal_documents


# ---------------------------------------------------------------------------
# State Definition
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    """State schema for the Legal AI Agent."""
    messages: Annotated[Sequence[BaseMessage], add_messages]
    question: str
    documents: str
    generation: str
    retry_count: int
    total_latency: float


# ---------------------------------------------------------------------------
# Node Functions
# ---------------------------------------------------------------------------

def decompose_query(state: AgentState) -> dict:
    """
    Decompose the question into sub-queries if needed.
    """
    question = state.get("question", "")
    if not question:
        for msg in reversed(state["messages"]):
            if isinstance(msg, HumanMessage):
                question = msg.content
                break

    llm = get_llm(DEFAULT_GRADER_LLM)
    prompt = (
        "You are a legal search assistant. If the following legal question is complex "
        "and contains multiple distinct parts, break it down into a single, comprehensive "
        "search query that captures all sub-queries and relevant legal keywords. "
        "If it is already simple, just output the original question exactly.\n\n"
        f"Question: {question}\n\n"
        "Optimized Search Query:"
    )

    start = time.time()
    try:
        response = llm.invoke(prompt)
        optimized_question = response.content.strip()
    except Exception:
        optimized_question = question
    latency = time.time() - start

    return {
        "question": optimized_question,
        "total_latency": state.get("total_latency", 0) + latency,
    }


def route_and_retrieve(state: AgentState) -> dict:
    """
    Route the user query and retrieve relevant documents.
    Searches both case law and contracts in parallel.
    """
    question = state.get("question", "")
    if not question:
        # Extract from last human message
        for msg in reversed(state["messages"]):
            if isinstance(msg, HumanMessage):
                question = msg.content
                break

    start = time.time()

    # Search both stores
    case_results = search_case_law.invoke(question)
    contract_results = search_contracts.invoke(question)

    documents = (
        "=== CASE LAW ===\n" + case_results +
        "\n\n=== CONTRACTS ===\n" + contract_results
    )

    latency = time.time() - start

    return {
        "question": question,
        "documents": documents,
        "retry_count": state.get("retry_count", 0),
        "total_latency": state.get("total_latency", 0) + latency,
    }


def grade_documents(state: AgentState) -> dict:
    """
    Grade whether retrieved documents are relevant to the question.
    Returns the state unchanged — routing is handled by conditional edges.
    """
    # Grading is implicit in the routing decision
    return state


def decide_relevance(state: AgentState) -> str:
    """
    Conditional edge: decide if documents are relevant enough to generate,
    or if we need to rewrite the query.
    """
    documents = state.get("documents", "")
    retry_count = state.get("retry_count", 0)

    # If we've already retried twice, generate with what we have
    if retry_count >= 2:
        return "generate"

    # Use LLM to grade relevance
    llm = get_llm(DEFAULT_GRADER_LLM)
    question = state.get("question", "")

    grading_prompt = (
        f"Question: {question}\n\n"
        f"Retrieved Documents (first 2000 chars):\n{documents[:2000]}\n\n"
        "Are these documents relevant enough to answer the question?\n"
        "Respond with ONLY 'relevant' or 'not_relevant'."
    )

    try:
        response = llm.invoke(grading_prompt)
        grade = response.content.strip().lower()
        if "not_relevant" in grade or "not relevant" in grade:
            return "rewrite"
    except Exception:
        pass

    return "generate"


def rewrite_query(state: AgentState) -> dict:
    """Rewrite the query for better retrieval results."""
    llm = get_llm(DEFAULT_GRADER_LLM)
    question = state.get("question", "")

    rewrite_prompt = (
        "You are a legal query optimizer. The original search did not find "
        "sufficiently relevant documents. Rewrite the query using more specific "
        "legal terminology.\n\n"
        f"Original Query: {question}\n\n"
        "Rewritten Query (provide ONLY the new query):"
    )

    start = time.time()
    response = llm.invoke(rewrite_prompt)
    new_question = response.content.strip()
    latency = time.time() - start

    return {
        "question": new_question,
        "retry_count": state.get("retry_count", 0) + 1,
        "total_latency": state.get("total_latency", 0) + latency,
    }


def generate_answer(state: AgentState) -> dict:
    """Generate a final cited answer using the retrieved documents."""
    llm = get_llm(DEFAULT_GENERATOR_LLM)
    question = state.get("question", "")
    documents = state.get("documents", "")

    system_msg = DEFENSIVE_PROMPT + "\n\n" + LEGAL_SYSTEM_PROMPT

    prompt = COT_LEGAL_PROMPT.format(
        question=question,
        context=documents,
    )

    start = time.time()
    response = llm.invoke([
        SystemMessage(content=system_msg),
        HumanMessage(content=prompt),
    ])
    latency = time.time() - start

    generation = response.content

    return {
        "generation": generation,
        "messages": [AIMessage(content=generation)],
        "total_latency": state.get("total_latency", 0) + latency,
    }


# ---------------------------------------------------------------------------
# Graph Construction
# ---------------------------------------------------------------------------

def build_legal_agent(checkpointer=None):
    """
    Build the LangGraph legal agent with the following flow:

    User Question → Route & Retrieve → Grade Documents
                                          ↓
                        ┌─── relevant ────┤
                        ↓                 ↓ not_relevant
                    Generate         Rewrite Query → Route & Retrieve (loop)
                        ↓
                       END
    """
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("decompose_query", decompose_query)
    workflow.add_node("route_and_retrieve", route_and_retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("rewrite_query", rewrite_query)
    workflow.add_node("generate_answer", generate_answer)

    # Set entry point
    workflow.set_entry_point("decompose_query")

    # Add edges
    workflow.add_edge("decompose_query", "route_and_retrieve")
    workflow.add_edge("route_and_retrieve", "grade_documents")

    # Conditional edge: grade → generate or rewrite
    workflow.add_conditional_edges(
        "grade_documents",
        decide_relevance,
        {
            "generate": "generate_answer",
            "rewrite": "rewrite_query",
        },
    )

    # Rewrite loops back to retrieve
    workflow.add_edge("rewrite_query", "route_and_retrieve")

    # Generate ends the flow
    workflow.add_edge("generate_answer", END)

    # Compile with optional checkpointer for memory
    if checkpointer is None:
        checkpointer = MemorySaver()

    return workflow.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# Convenience Functions
# ---------------------------------------------------------------------------

def create_agent():
    """Create the legal agent with memory."""
    return build_legal_agent()


def query_agent(agent, question: str, thread_id: str = "default") -> dict:
    """
    Query the legal agent and return structured results.

    Returns:
        dict with 'answer', 'latency_seconds', 'retry_count'
    """
    config = {"configurable": {"thread_id": thread_id}}

    start = time.time()
    result = agent.invoke(
        {
            "messages": [HumanMessage(content=question)],
            "question": question,
            "documents": "",
            "generation": "",
            "retry_count": 0,
            "total_latency": 0,
        },
        config=config,
    )
    total_time = time.time() - start

    return {
        "question": question,
        "answer": result.get("generation", "No answer generated"),
        "latency_seconds": round(total_time, 3),
        "internal_latency": round(result.get("total_latency", 0), 3),
        "retry_count": result.get("retry_count", 0),
    }
