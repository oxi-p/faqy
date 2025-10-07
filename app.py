import streamlit as st

st.set_page_config(
    page_title="FAQ RAG Application",
    page_icon="❓",
)

st.title("❓ FAQ RAG Application")

st.write("""
Welcome to the FAQ RAG Application! This application is designed to answer your questions based on a knowledge base of frequently asked questions.

### How to use this application:
""")
st.page_link("pages/Upload.py", label="**1. Upload your data**", icon="📤")
st.page_link("pages/Chat.py", label="**2. Chat with the application**", icon="💬")

st.write("""
### Project Overview:
This application is a Retrieval-Augmented Generation (RAG) pipeline over structured FAQ datasets. It uses a hybrid search approach (dense and keyword-based) to find the most relevant answers to your questions. The pipeline also includes a reranking step to improve the accuracy of the results.
""")

st.markdown("""
### Architecture Diagram
```mermaid
graph TD
    A[CSV Upload] -->|Validate & Clean| B[Embed Questions & Answers]
    B --> C[Store in FAISS Vector DB]
    C --> D[User Query]
    D -->|Rephrase Query| E[Vector Search + Keyword Search]
    E --> F[Reranker]
    F -->|Top-k Results| G[LLM Response Generation]
    G --> H[Streamlit Chat UI]
```
""")

st.markdown("""
### Features:
-   CSV upload and ingestion
-   Embedding, indexing, and retrieval over Q&A pairs
-   Chat-based Q&A interface
-   Configurable LLM backends (OpenAI or Local Ollama)
-   Accurate and explainable responses with query rephrasing, hybrid search, and reranking
""")