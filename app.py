import streamlit as st
from rag import LocalRAG
import os

st.set_page_config(page_title="LocalVaultQA", layout="wide")

# Initialize RAG engine in session state to persist connection
if "rag" not in st.session_state:
    try:
        st.session_state.rag = LocalRAG()
        st.success("Connected to RAG Engine")
    except Exception as e:
        st.error(f"Failed to connect to backend: {e}")
        st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar
with st.sidebar:
    st.title("LocalVaultQA 🔐")
    st.markdown("Run specific local RAG with **Ollama** + **Cosdata**.\n\n**Supported formats:** PDF, DOCX, TXT, EPUB")
    
    uploaded_file = st.file_uploader("Upload Document", type=["pdf", "docx", "txt", "epub"])
    
    if st.button("Index Docs") and uploaded_file:
        with st.spinner("Indexing..."):
            try:
                # Unpack the tuple (count, ids) returned by ingest
                num_chunks, _ = st.session_state.rag.ingest(uploaded_file, uploaded_file.name)
                st.success(f"Indexed {num_chunks} chunks from {uploaded_file.name}!")
            except Exception as e:
                st.error(f"Indexing failed: {e}")

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# Main Chat Interface
st.header("Ask your documents using Cosdata Hybrid Search")

# Advanced Options
with st.expander("⚙️ Advanced Search Settings", expanded=False):
    col1, col2 = st.columns(2)
    with col1:
        search_mode = st.radio(
            "Search Mode",
            ("hybrid", "dense", "text"),
            format_func=lambda x: {
                "hybrid": "Hybrid (Dense + BM25) 🚀",
                "dense": "Dense Only (Semantic) 🧠",
                "text": "Text Only (BM25) 📝"
            }[x],
            index=0
        )
    with col2:
        top_k = st.slider("Top K Results", 1, 20, 5)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "metrics" in message:
             st.caption(f"🔧 {message['metrics']}")

if prompt := st.chat_input("What is your question?"):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner(f"Searching with {search_mode} mode..."):
            # Retrieve
            start_hash = hash(prompt)
            context = st.session_state.rag.query(prompt, top_k=top_k, mode=search_mode)
            
            # Generate
            response = st.session_state.rag.generate(prompt, context)
            
            st.markdown(response)
            
            # Metrics / Showcase
            metrics_text = f"Mode: {search_mode} | Retrieved: {len(context)} docs | Source: Cosdata HNSW/BM25"
            st.caption(metrics_text)
            
            # Append assistant message with metrics
            st.session_state.messages.append({
                "role": "assistant", 
                "content": response,
                "metrics": metrics_text
            })
