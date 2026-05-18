"""
Evaluation framework for the Legal AI Assistant.
Measures Faithfulness, Task Success Rate, Latency, and Cost.
"""

import time
import json
from typing import List, Dict, Any, Optional
from src.config import get_llm, DEFAULT_EVALUATOR_LLM, MODELS


# ---------------------------------------------------------------------------
# Test Scenarios (from the project guide)
# ---------------------------------------------------------------------------

TEST_SCENARIOS = [
    {
        "id": 1,
        "name": "Force Majeure in Supply Chain Contracts",
        "query": "Does COVID-19 qualify as force majeure under a supply contract clause listing natural disasters and governmental action?",
        "expected_topics": ["force majeure", "COVID-19", "governmental action", "frustration of purpose"],
    },
    {
        "id": 2,
        "name": "Non-Compete Clause Enforceability",
        "query": "Enforceability of non-compete clauses under California Business and Professions Code Section 16600 for tech employees",
        "expected_topics": ["non-compete", "California", "Section 16600", "void"],
    },
    {
        "id": 3,
        "name": "GDPR Data Breach Liability",
        "query": "GDPR Article 32 security obligations for cloud data processors and liability under data processing agreements",
        "expected_topics": ["GDPR", "Article 32", "data processor", "security measures"],
    },
    {
        "id": 4,
        "name": "IP Ownership in Employment",
        "query": "Employee IP assignment clause enforceability for inventions developed on personal time under California Labor Code 2870",
        "expected_topics": ["IP assignment", "personal time", "Labor Code 2870", "personal resources"],
    },
    {
        "id": 5,
        "name": "Liquidated Damages vs. Penalty Clauses",
        "query": "Liquidated damages clause enforceability test genuine pre-estimate of loss versus unenforceable penalty clause",
        "expected_topics": ["liquidated damages", "penalty", "genuine pre-estimate", "Cavendish Square"],
    },
    {
        "id": 6,
        "name": "SaaS Auto-Renewal Dispute",
        "query": "Auto-renewal clause enforceability conspicuous notice requirement SaaS enterprise contracts electronic signature",
        "expected_topics": ["auto-renewal", "conspicuous notice", "electronic signature", "cancellation"],
    },
    {
        "id": 7,
        "name": "Wrongful Termination — Whistleblower",
        "query": "Whistleblower retaliation wrongful termination at-will employment exceptions Sarbanes-Oxley private company",
        "expected_topics": ["whistleblower", "retaliation", "at-will", "Sarbanes-Oxley"],
    },
    {
        "id": 8,
        "name": "Construction Contract Scope Creep",
        "query": "Construction contract change order validity verbal instructions scope of work dispute unjust enrichment",
        "expected_topics": ["change order", "scope of work", "unjust enrichment", "verbal instruction"],
    },
    {
        "id": 9,
        "name": "Trade Secret Misappropriation",
        "query": "Trade secret misappropriation customer list Defend Trade Secrets Act injunctive relief departing employee",
        "expected_topics": ["trade secret", "DTSA", "customer list", "injunctive relief"],
    },
    {
        "id": 10,
        "name": "Arbitration Clause Unconscionability",
        "query": "Mandatory arbitration clause class action waiver unconscionability consumer contracts small value claims",
        "expected_topics": ["arbitration", "class action waiver", "unconscionability", "AT&T Mobility v. Concepcion"],
    },
]


# ---------------------------------------------------------------------------
# Faithfulness Evaluation
# ---------------------------------------------------------------------------

def evaluate_faithfulness(
    question: str,
    answer: str,
    context: str,
    model_key: str = DEFAULT_EVALUATOR_LLM,
) -> dict:
    """
    Evaluate if the answer is faithful to the retrieved context.
    Uses an LLM-as-judge approach.

    Returns:
        dict with 'score' (0.0-1.0), 'claims', 'supported_claims', 'explanation'
    """
    llm = get_llm(model_key)

    eval_prompt = f"""You are evaluating the faithfulness of an AI-generated legal answer.
Faithfulness measures whether EVERY claim in the answer is supported by the retrieved context.

QUESTION: {question}

RETRIEVED CONTEXT:
{context[:3000]}

AI-GENERATED ANSWER:
{answer}

EVALUATION TASK:
1. Extract each factual claim from the answer (list them)
2. For each claim, check if it is supported by the context (yes/no)
3. Calculate the faithfulness score = (supported claims) / (total claims)

Respond in this exact JSON format:
{{
    "claims": ["claim 1", "claim 2", ...],
    "supported": [true, false, ...],
    "score": 0.0 to 1.0,
    "explanation": "Brief explanation"
}}"""

    try:
        response = llm.invoke(eval_prompt)
        content = response.content.strip()

        # Extract JSON from response
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]

        result = json.loads(content)
        return {
            "score": float(result.get("score", 0)),
            "claims": result.get("claims", []),
            "supported_claims": sum(1 for s in result.get("supported", []) if s),
            "total_claims": len(result.get("claims", [])),
            "explanation": result.get("explanation", ""),
        }
    except Exception as e:
        return {
            "score": 0.0,
            "claims": [],
            "supported_claims": 0,
            "total_claims": 0,
            "explanation": f"Evaluation error: {str(e)}",
        }


# ---------------------------------------------------------------------------
# Task Success Rate
# ---------------------------------------------------------------------------

def evaluate_task_success(
    question: str,
    answer: str,
    expected_topics: List[str],
    model_key: str = DEFAULT_EVALUATOR_LLM,
) -> dict:
    """
    Evaluate if the agent successfully completed the task.
    Checks if the answer addresses the expected legal topics.
    """
    llm = get_llm(model_key)

    eval_prompt = f"""Evaluate whether this legal AI answer successfully addresses the question.

QUESTION: {question}

ANSWER:
{answer}

EXPECTED TOPICS TO COVER: {', '.join(expected_topics)}

EVALUATION CRITERIA:
1. Does the answer address the main legal question? (yes/no)
2. Which expected topics are covered?
3. Is the answer well-structured with citations?
4. Does it include a legal disclaimer?

Respond in this exact JSON format:
{{
    "success": true or false,
    "topics_covered": ["topic1", "topic2"],
    "topics_missing": ["topic3"],
    "coverage_score": 0.0 to 1.0,
    "has_citations": true or false,
    "has_disclaimer": true or false,
    "explanation": "Brief explanation"
}}"""

    try:
        response = llm.invoke(eval_prompt)
        content = response.content.strip()

        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]

        result = json.loads(content)
        return {
            "success": result.get("success", False),
            "coverage_score": float(result.get("coverage_score", 0)),
            "topics_covered": result.get("topics_covered", []),
            "topics_missing": result.get("topics_missing", []),
            "has_citations": result.get("has_citations", False),
            "has_disclaimer": result.get("has_disclaimer", False),
            "explanation": result.get("explanation", ""),
        }
    except Exception as e:
        return {
            "success": False,
            "coverage_score": 0.0,
            "topics_covered": [],
            "topics_missing": expected_topics,
            "has_citations": False,
            "has_disclaimer": False,
            "explanation": f"Evaluation error: {str(e)}",
        }


# ---------------------------------------------------------------------------
# Cost Estimation
# ---------------------------------------------------------------------------

def estimate_cost(
    input_tokens: int,
    output_tokens: int,
    model_key: str = DEFAULT_EVALUATOR_LLM,
) -> dict:
    """Estimate cost based on token usage and model pricing."""
    model_cfg = MODELS.get(model_key, {})
    cost_in = model_cfg.get("cost_per_1m_input", 0)
    cost_out = model_cfg.get("cost_per_1m_output", 0)

    input_cost = (input_tokens / 1_000_000) * cost_in
    output_cost = (output_tokens / 1_000_000) * cost_out
    total_cost = input_cost + output_cost

    return {
        "model": model_key,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "input_cost_usd": round(input_cost, 6),
        "output_cost_usd": round(output_cost, 6),
        "total_cost_usd": round(total_cost, 6),
    }


# ---------------------------------------------------------------------------
# Full Evaluation Pipeline
# ---------------------------------------------------------------------------

def run_full_evaluation(
    agent_query_fn,
    context_fn=None,
    scenarios: List[dict] = None,
    model_key: str = DEFAULT_EVALUATOR_LLM,
) -> dict:
    """
    Run the full evaluation pipeline across all test scenarios.

    Args:
        agent_query_fn: Function that takes a question string and returns
                       dict with 'answer', 'latency_seconds'.
        context_fn: Optional function that takes a question and returns
                   the retrieved context string.
        scenarios: List of test scenarios (defaults to TEST_SCENARIOS).
        model_key: Model to use for evaluation.

    Returns:
        dict with per-scenario results and aggregate metrics.
    """
    scenarios = scenarios or TEST_SCENARIOS
    results = []

    for scenario in scenarios:
        print(f"\n📋 Evaluating Scenario {scenario['id']}: {scenario['name']}")

        # Query the agent
        query_result = agent_query_fn(scenario["query"])
        answer = query_result["answer"]
        latency = query_result["latency_seconds"]

        # Get context if available
        context = ""
        if context_fn:
            context = context_fn(scenario["query"])

        # Evaluate faithfulness
        faithfulness = {"score": 0.0, "explanation": "No context provided"}
        if context:
            faithfulness = evaluate_faithfulness(
                scenario["query"], answer, context, model_key
            )

        # Evaluate task success
        task_success = evaluate_task_success(
            scenario["query"], answer, scenario["expected_topics"], model_key
        )

        result = {
            "scenario_id": scenario["id"],
            "scenario_name": scenario["name"],
            "query": scenario["query"],
            "answer": answer,
            "latency_seconds": latency,
            "faithfulness_score": faithfulness["score"],
            "faithfulness_explanation": faithfulness.get("explanation", ""),
            "task_success": task_success["success"],
            "coverage_score": task_success["coverage_score"],
            "topics_covered": task_success["topics_covered"],
            "topics_missing": task_success["topics_missing"],
            "has_citations": task_success["has_citations"],
            "has_disclaimer": task_success["has_disclaimer"],
        }
        results.append(result)

        print(f"   ✅ Faithfulness: {faithfulness['score']:.2f} | "
              f"Success: {task_success['success']} | "
              f"Latency: {latency:.2f}s")

    # Aggregate metrics
    avg_faithfulness = sum(r["faithfulness_score"] for r in results) / len(results)
    avg_latency = sum(r["latency_seconds"] for r in results) / len(results)
    success_rate = sum(1 for r in results if r["task_success"]) / len(results)
    avg_coverage = sum(r["coverage_score"] for r in results) / len(results)

    summary = {
        "total_scenarios": len(results),
        "avg_faithfulness": round(avg_faithfulness, 3),
        "avg_latency_seconds": round(avg_latency, 3),
        "task_success_rate": round(success_rate, 3),
        "avg_coverage_score": round(avg_coverage, 3),
        "results": results,
    }

    print(f"\n{'='*60}")
    print(f"📊 EVALUATION SUMMARY")
    print(f"{'='*60}")
    print(f"   Scenarios Tested:    {summary['total_scenarios']}")
    print(f"   Avg Faithfulness:    {summary['avg_faithfulness']:.3f}")
    print(f"   Task Success Rate:   {summary['task_success_rate']:.1%}")
    print(f"   Avg Coverage:        {summary['avg_coverage_score']:.3f}")
    print(f"   Avg Latency:         {summary['avg_latency_seconds']:.3f}s")
    print(f"{'='*60}")

    return summary
