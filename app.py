"""
Legal AI Assistant — Streamlit Chat Interface
Agentic RAG-powered legal research assistant with conversation memory.
"""

import streamlit as st
import time
import os
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Legal AI Assistant — Agentic RAG",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS for Professional Legal Styling
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global Styles */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Header Styling */
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(255,255,255,0.05);
    }
    .main-header h1 {
        color: #e2e8f0;
        font-size: 1.8rem;
        font-weight: 700;
        margin: 0;
    }
    .main-header p {
        color: #94a3b8;
        font-size: 0.95rem;
        margin: 0.3rem 0 0 0;
    }

    /* Disclaimer Banner */
    .disclaimer-banner {
        background: linear-gradient(90deg, #7f1d1d22, #92400e22);
        border: 1px solid #b9544433;
        border-radius: 8px;
        padding: 0.7rem 1rem;
        margin-bottom: 1rem;
        font-size: 0.82rem;
        color: #fbbf24;
    }

    /* Chat Message Styling */
    .stChatMessage {
        border-radius: 12px !important;
        border: 1px solid rgba(255,255,255,0.05) !important;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
    }
    [data-testid="stSidebar"] .stMarkdown h3 {
        color: #e2e8f0;
    }

    /* Stats Cards */
    .stat-card {
        background: linear-gradient(135deg, #1e293b, #334155);
        border: 1px solid #475569;
        border-radius: 10px;
        padding: 0.8rem;
        margin: 0.3rem 0;
        text-align: center;
    }
    .stat-card .stat-value {
        font-size: 1.4rem;
        font-weight: 700;
        color: #38bdf8;
    }
    .stat-card .stat-label {
        font-size: 0.75rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* Source Panel */
    .source-panel {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 1rem;
        margin-top: 0.5rem;
    }
    .source-panel h4 {
        color: #38bdf8;
        margin: 0 0 0.5rem 0;
    }
    .source-item {
        background: #0f172a;
        border-left: 3px solid #38bdf8;
        padding: 0.5rem 0.8rem;
        margin: 0.3rem 0;
        border-radius: 0 6px 6px 0;
        font-size: 0.85rem;
        color: #cbd5e1;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #1d4ed8, #2563eb);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
        font-weight: 500;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #2563eb, #3b82f6);
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.3);
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Initialize Session State
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "agent" not in st.session_state:
    st.session_state.agent = None
if "total_queries" not in st.session_state:
    st.session_state.total_queries = 0
if "total_latency" not in st.session_state:
    st.session_state.total_latency = 0
if "vector_stores_ready" not in st.session_state:
    st.session_state.vector_stores_ready = False


# ---------------------------------------------------------------------------
# Agent Initialization
# ---------------------------------------------------------------------------
@st.cache_resource
def initialize_agent():
    """Initialize the legal agent and vector stores."""
    try:
        from src.document_loader import load_all_documents
        from src.text_splitter import split_documents
        from src.vector_store import load_or_build_stores
        from src.agent import create_agent

        # Load and process documents
        docs = load_all_documents()
        case_chunks = split_documents(docs["case_law"])
        contract_chunks = split_documents(docs["contracts"])

        # Build or load vector stores
        load_or_build_stores(case_chunks, contract_chunks)

        # Create agent
        agent = create_agent()
        return agent, True

    except Exception as e:
        st.error(f"Failed to initialize: {str(e)}")
        return None, False


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚖️ Legal AI Assistant")
    st.markdown("---")

    # Model info
    st.markdown("### 🤖 Model Configuration")
    st.markdown("""
    - **LLM**: Google Gemini 1.5 Pro
    - **Embeddings**: Google text-embedding-004
    - **Vector Store**: FAISS (local)
    - **Agent**: LangGraph StatefulAgent
    """)

    st.markdown("---")

    # Upload Document
    st.markdown("### 📤 Upload Document")
    uploaded_file = st.file_uploader("Upload a legal document (.txt)", type=["txt"])
    doc_type = st.selectbox("Document Type", ["contracts", "case_law"])
    if uploaded_file and st.button("Upload & Index"):
        import os
        from src.config import DATA_DIR
        save_dir = os.path.join(DATA_DIR, doc_type)
        os.makedirs(save_dir, exist_ok=True)
        file_path = os.path.join(save_dir, uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.success(f"Uploaded {uploaded_file.name} to {doc_type}!")
        
        # Trigger rebuild
        st.cache_resource.clear()
        st.session_state.vector_stores_ready = False
        st.rerun()

    st.markdown("---")

    # Stats
    st.markdown("### 📊 Session Stats")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-value">{st.session_state.total_queries}</div>
            <div class="stat-label">Queries</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        avg_latency = (st.session_state.total_latency / max(st.session_state.total_queries, 1))
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-value">{avg_latency:.1f}s</div>
            <div class="stat-label">Avg Latency</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Sample queries
    st.markdown("### 💡 Sample Queries")
    sample_queries = [
        "Does COVID-19 qualify as force majeure?",
        "Is a non-compete enforceable in California?",
        "What are GDPR Article 32 requirements?",
        "Can an employer claim IP for personal inventions?",
        "Is this liquidated damages clause a penalty?",
    ]

    for query in sample_queries:
        if st.button(f"📎 {query[:45]}...", key=f"sample_{hash(query)}"):
            st.session_state.sample_query = query

    st.markdown("---")

    # Actions
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.session_state.total_queries = 0
        st.session_state.total_latency = 0
        st.rerun()

    if st.button("🔄 Rebuild Vector Stores"):
        st.cache_resource.clear()
        st.session_state.vector_stores_ready = False
        st.rerun()


# ---------------------------------------------------------------------------
# Main Content
# ---------------------------------------------------------------------------

# Header
st.markdown("""
<div class="main-header">
    <h1>⚖️ Legal AI Research Assistant</h1>
    <p>Agentic RAG-powered assistant for case law and contract analysis • Powered by Google Gemini</p>
</div>
""", unsafe_allow_html=True)

# Disclaimer
st.markdown("""
<div class="disclaimer-banner">
    ⚠️ <strong>Legal Disclaimer:</strong> This is an AI-powered research tool for educational purposes only.
    All outputs are generated from synthetic legal documents. Consult a licensed attorney for actual legal advice.
</div>
""", unsafe_allow_html=True)

# Initialize agent
if st.session_state.agent is None:
    with st.spinner("🔧 Initializing Legal AI Assistant — loading documents and building vector stores..."):
        agent, ready = initialize_agent()
        if ready:
            st.session_state.agent = agent
            st.session_state.vector_stores_ready = True
            st.success("✅ System ready! Ask your legal question below.")
        else:
            st.error("❌ Failed to initialize. Check your GOOGLE_API_KEY in .env file.")
            st.stop()

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and "latency" in message:
            st.caption(f"⏱️ Response time: {message['latency']:.2f}s")

# Handle sample query from sidebar
if "sample_query" in st.session_state:
    prompt = st.session_state.pop("sample_query")
else:
    prompt = st.chat_input("Ask a legal question... (e.g., 'Can COVID-19 be considered force majeure?')")

# Process user input
if prompt:
    # Display user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("🔍 Searching legal databases and analyzing..."):
            try:
                from src.agent import query_agent

                result = query_agent(
                    st.session_state.agent,
                    prompt,
                    thread_id=f"streamlit_{id(st.session_state)}",
                )

                answer = result["answer"]
                latency = result["latency_seconds"]

                st.markdown(answer)
                st.caption(f"⏱️ Response time: {latency:.2f}s | Retries: {result.get('retry_count', 0)}")

                # Update stats
                st.session_state.total_queries += 1
                st.session_state.total_latency += latency

                # Save to history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "latency": latency,
                })

            except Exception as e:
                error_msg = f"❌ Error: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg,
                })
