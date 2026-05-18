# ⚖️ Legal AI Assistant — Agentic RAG for Case Law & Contracts

A production-like Legal AI Assistant that combines Retrieval-Augmented Generation (RAG) with agentic reasoning to help lawyers and law students find, analyze, and reason over legal documents.

**Powered by Google Gemini** — requires only a single API key.

## 🏗️ Architecture

```
User Question → Agent (LangGraph)
                    ↓
              Route & Retrieve ──→ Case Law FAISS Store
                    │          ──→ Contracts FAISS Store
                    ↓
              Grade Documents
                    ↓
         ┌── Relevant ──┐
         ↓              ↓ Not Relevant
      Generate    Rewrite Query → Re-retrieve (max 2 retries)
         ↓
    Cited Answer + Disclaimer
```

## 🚀 Quick Start

### 1. Clone & Setup
```bash
cd antigravity
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure API Key
```bash
cp .env.example .env
# Edit .env and add your Google API key
```

Get your key at: https://aistudio.google.com/apikey

### 3. Run the Streamlit App
```bash
streamlit run app.py
```

### 4. Or run the notebooks
```bash
jupyter notebook notebooks/
```

## 📁 Project Structure

```
├── app.py                    # Streamlit chat UI
├── src/
│   ├── config.py             # Settings, API keys, model configs
│   ├── prompts.py            # Legal system prompts, few-shot, CoT
│   ├── document_loader.py    # PDF/text ingestion
│   ├── text_splitter.py      # Legal-aware chunking
│   ├── embeddings.py         # Google & HuggingFace embeddings
│   ├── vector_store.py       # FAISS vector store management
│   ├── rag_chain.py          # Classic RAG chain (LangChain LCEL)
│   ├── tools.py              # Agent tools (search, summarize, draft)
│   ├── agent.py              # LangGraph stateful agent
│   └── evaluation.py         # Faithfulness, latency, cost metrics
├── data/
│   ├── case_law/             # 10 synthetic court opinions
│   └── contracts/            # 10 synthetic legal contracts
├── notebooks/                # Phase 1-6 Jupyter notebooks
├── reports/                  # Evaluation & model selection reports
└── vectorstores/             # Persisted FAISS indexes (auto-generated)
```

## 📋 Project Phases

| Phase | Topic | Notebook |
|:-----:|-------|----------|
| 1 | Gen AI Fundamentals + Prompt Engineering | `01_fundamentals.ipynb` |
| 2 | Multi-Provider Model Exploration | `02_model_comparison.ipynb` |
| 3 | RAG Pipeline with LangChain | `03_rag_pipeline.ipynb` |
| 4 | LangGraph Stateful Agent | `04_agent_building.ipynb` |
| 5 | Agent Evaluation | `05_evaluation.ipynb` |
| 6 | Model Selection (HELM, Artificial Analysis, Arena) | `06_model_selection.ipynb` |

## 🧪 10 Test Scenarios

1. Force Majeure in Supply Chain Contracts
2. Non-Compete Clause Enforceability (California)
3. GDPR Data Breach Liability
4. IP Ownership in Employment
5. Liquidated Damages vs. Penalty Clauses
6. SaaS Auto-Renewal Dispute
7. Wrongful Termination — Whistleblower
8. Construction Contract Scope Creep
9. Trade Secret Misappropriation
10. Arbitration Clause Unconscionability

## 🤖 Tech Stack

| Component | Technology |
|-----------|-----------|
| **LLM (Generator)** | Google Gemini 1.5 Pro |
| **LLM (Router/Grader)** | Google Gemini 2.0 Flash |
| **Embeddings** | Google text-embedding-004 |
| **Vector Store** | FAISS (local) |
| **Agent Framework** | LangGraph |
| **RAG Framework** | LangChain |
| **UI** | Streamlit |
| **Evaluation** | Custom (LLM-as-judge) |

## ⚠️ Disclaimer

This project uses **synthetic legal documents only** for educational purposes. Never upload real client documents to cloud APIs. This is AI-generated legal research — always consult a licensed attorney.
