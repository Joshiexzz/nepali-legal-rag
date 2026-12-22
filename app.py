# Load these two first. On Windows with Python 3.14, Python crashed at startup
# (error 0xc0000374) when they were loaded after the machine learning packages.
import zoneinfo
import pandas

import streamlit as st
import os
from dotenv import load_dotenv

# Force load environment variables
load_dotenv(override=True)

# Exact imports based on your main.py
from src.retrieval.hybrid_retriever import CrossLingualRetriever
from src.rag_engine.generator import ExplainableRAGGenerator

# Streamlit Page Config
st.set_page_config(
    page_title="Nepali Legal RAG",
    page_icon="⚖️",
    layout="wide"
)

# Cache system loading so Qdrant and BM25 load ONCE on boot
@st.cache_resource
def init_rag_system():
    retriever = CrossLingualRetriever()
    retriever.setup_databases()  # Loads Qdrant & metadata index
    generator = ExplainableRAGGenerator()
    return retriever, generator

# App Title & UI Header
st.title("⚖️ Nepali Legal Precedent AI Research System")
st.caption("Cross-lingual RAG pipeline searching 250,000+ Nepal Supreme Court vector chunks using English legal queries.")

# Sidebar Configuration
with st.sidebar:
    st.header("⚙️ System Status")
    st.markdown("""
    * **Retriever:** `CrossLingualRetriever`
    * **Vector DB:** Qdrant (Local)
    * **Embedding Model:** `multilingual-e5-large-nep`
    * **Generator:** Gemini Flash
    """)
    st.divider()
    st.info("💡 **Tip:** Enter a legal question in English to search original Supreme Court precedents.")

# Bootstrapping system
with st.spinner("Booting up local vector index, metadata, and AI models..."):
    try:
        retriever, generator = init_rag_system()
        st.sidebar.success("System Ready!")
    except Exception as e:
        st.error(f"❌ Initialization Error: {e}")
        st.stop()

# User Input
query = st.text_area(
    "Enter your legal query in English:",
    placeholder="e.g., How does the Supreme Court of Nepal interpret the Right to a Clean Environment under the Constitutional Right to Life?",
    height=100
)

if st.button("🔎 Search & Generate Brief", type="primary"):
    if not query.strip():
        st.warning("Please enter a valid legal query.")
    else:
        # Step 1: Retrieval
        with st.spinner("Searching Nepali precedents in Qdrant & BM25..."):
            contexts = retriever.retrieve(query, top_k=3, keywords=generator.nepali_keywords(query))
        
        if not contexts:
            st.error("No relevant precedents found in vector database.")
        else:
            # Step 2: Display Tabs
            tab_brief, tab_sources = st.tabs(["📄 Generated Legal Brief", f"📚 Retrieved Contexts ({len(contexts)})"])
            
            with tab_sources:
                st.subheader("Top Matching Precedent Chunks")
                for i, ctx in enumerate(contexts, 1):
                    case_id = ctx.get('case_id', 'N/A')
                    year = ctx.get('year', 'N/A')
                    bench = ctx.get('bench', 'N/A')
                    
                    with st.expander(f"Precedent #{i} — Case ID: {case_id} | Year: {year} | Bench: {bench}", expanded=True):
                        st.markdown("**Original Case Text Segment:**")
                        st.write(ctx.get("text", ""))

            with tab_brief:
                with st.spinner("Synthesizing grounded summary with Gemini..."):
                    brief = generator.generate_legal_brief(query, contexts)
                
                st.subheader("Structured Legal Research Brief")
                st.markdown(brief)