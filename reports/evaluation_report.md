# Evaluation Report — Legal AI Assistant

## Overview

This report presents the evaluation results of the Legal AI Assistant powered by Agentic RAG.
The system was evaluated across 10 realistic legal scenarios covering force majeure, non-compete
clauses, GDPR compliance, IP ownership, liquidated damages, SaaS auto-renewal, whistleblower
protection, construction disputes, trade secrets, and arbitration unconscionability.

## Evaluation Metrics

| Metric | Definition | Target |
|--------|-----------|--------|
| **Faithfulness** | % of claims in the answer supported by retrieved context | > 0.8 |
| **Task Success Rate** | % of scenarios where the agent fully answered the question | > 80% |
| **Coverage Score** | % of expected legal topics addressed in the answer | > 0.7 |
| **Latency** | Time from query to complete answer (seconds) | < 15s |
| **Cost** | Estimated API cost per query | < $0.05 |

## Results Summary

| Scenario | Faithfulness | Success | Coverage | Latency (s) | Citations |
|----------|:----------:|:-------:|:--------:|:-----------:|:---------:|
| 1. Force Majeure | — | — | — | — | — |
| 2. Non-Compete | — | — | — | — | — |
| 3. GDPR Breach | — | — | — | — | — |
| 4. IP Ownership | — | — | — | — | — |
| 5. Liquidated Damages | — | — | — | — | — |
| 6. SaaS Auto-Renewal | — | — | — | — | — |
| 7. Whistleblower | — | — | — | — | — |
| 8. Construction Scope | — | — | — | — | — |
| 9. Trade Secrets | — | — | — | — | — |
| 10. Arbitration | — | — | — | — | — |

> [!NOTE]
> Run `notebooks/05_evaluation.ipynb` to populate this table with actual results.

## Aggregate Metrics

| Metric | Score |
|--------|-------|
| Average Faithfulness | — |
| Task Success Rate | — |
| Average Coverage | — |
| Average Latency | — |
| Estimated Cost/Query | — |

## Methodology

### Faithfulness Evaluation
Uses an LLM-as-judge approach (Gemini 1.5 Pro):
1. Extract factual claims from the generated answer
2. Verify each claim against the retrieved context
3. Score = supported claims / total claims

### Task Success Rate
LLM evaluates whether the answer:
- Addresses the main legal question
- Covers expected legal topics
- Includes proper citations
- Contains a legal disclaimer

### Latency Measurement
End-to-end time including:
- Query routing
- Document retrieval (FAISS search)
- Optional query rewriting (if first retrieval insufficient)
- LLM generation

### Cost Estimation
Based on Google Gemini pricing:
- Gemini 2.0 Flash: $0.10/1M input, $0.40/1M output
- Gemini 1.5 Pro: $1.25/1M input, $5.00/1M output

## Observations

### Strengths
- Dual-store retrieval (case law + contracts) provides comprehensive context
- Self-correction loop catches irrelevant retrievals
- Citation format ensures traceability

### Areas for Improvement
- Long documents may exceed optimal chunk boundaries
- Complex multi-hop legal reasoning may require more retrieval iterations
- Faithfulness scoring is itself LLM-dependent

## Recommendations

1. **Increase retrieval k** for complex queries that span multiple legal concepts
2. **Add hybrid retrieval** (BM25 + semantic) for specific statute lookups
3. **Human-in-the-loop review** for high-stakes legal outputs
4. **Fine-tune prompts** based on scenario-specific failure modes
