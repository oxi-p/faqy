
import os
import pickle
import faiss
import numpy as np
from dotenv import load_dotenv
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.embeddings.ollama import OllamaEmbedding
from sentence_transformers import CrossEncoder

# Load environment variables
load_dotenv()

from logger import get_logger
logger = get_logger(__name__)

LLM_PROVIDER = os.getenv("LLM_PROVIDER")
EMBEDDING_MODEL_PROVIDER = os.getenv("EMBEDDING_MODEL_PROVIDER")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
RERANKER_MODEL = os.getenv("RERANKER_MODEL")
TOP_K_CANDIDATES = int(os.getenv("TOP_K_CANDIDATES", 3))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", 0.4))
ENABLE_RERANKING = os.getenv("ENABLE_RERANKING", "false").lower() == "true"
RERANKER_CONFIDENCE_THRESHOLD = float(os.getenv("RERANKER_CONFIDENCE_THRESHOLD", 4.0))

faiss_index = None
documents = None

def reload_index():
    global faiss_index, documents
    try:
        faiss_index = faiss.read_index("data/faq_index.faiss")
        with open("data/documents.pkl", "rb") as f:
            documents = pickle.load(f)
        logger.info("Index reloaded successfully.")
    except (FileNotFoundError, RuntimeError):
        faiss_index = None
        documents = None
        logger.warning("Index not found.")

# Initial load of the index
reload_index()

# Initialize embedding model
if EMBEDDING_MODEL_PROVIDER == "OPENAI":
    embed_model = OpenAIEmbedding(model=EMBEDDING_MODEL_NAME, api_key=OPENAI_API_KEY)
else:
    embed_model = OllamaEmbedding(model_name=EMBEDDING_MODEL_NAME)


reranker = None
if ENABLE_RERANKING:
    # Assuming RERANKER_MODEL is set correctly in .env and downloaded to ./my_reranker
    if not os.path.exists("./my_reranker"):
        os.makedirs("./my_reranker", exist_ok=True)

    reranker = CrossEncoder(RERANKER_MODEL, cache_folder="./my_reranker")

from llama_index.llms.openai import OpenAI
from llama_index.llms.ollama import Ollama

# Initialize LLM
if LLM_PROVIDER == "OPENAI":
    llm = OpenAI(model=os.getenv("LARGE_LANGUAGE_MODEL_NAME", "gpt-4o"), api_key=OPENAI_API_KEY)
else:
    llm = Ollama(model="gpt-oss:20b")

def vector_search(query: str) -> list[tuple[str, float]]:
    """Perform vector search using FAISS."""
    if faiss_index is None or documents is None:
        return []

    # Dense search (FAISS)
    query_embedding = embed_model.get_text_embedding(query)
    distances, indices = faiss_index.search(np.array([query_embedding]), TOP_K_CANDIDATES)
    faiss_results = []
    for i, dist in zip(indices[0], distances[0]):
        faiss_results.append((documents[i].text, 1.0 - dist)) # Convert distance to similarity

    return sorted(faiss_results, key=lambda item: item[1], reverse=True)

def rerank_results(query: str, search_results: list[tuple[str, float]]) -> list[tuple[str, float]]:
    """Rerank search results using a cross-encoder model."""
    if not search_results:
        return []

    doc_texts = [res[0] for res in search_results]
    
    # Prepare pairs for reranker
    rerank_pairs = [[query, doc_text] for doc_text in doc_texts]

    # Get reranker scores
    scores = reranker.predict(rerank_pairs)
    
    # Combine doc_texts with scores and sort
    reranked_results = zip(doc_texts, scores)
    sorted_reranked_results = sorted(reranked_results, key=lambda item: item[1], reverse=True)
    logger.info(f"Reranked results: {sorted_reranked_results}")
    return sorted_reranked_results

def retrieve_top_k(query: str) -> list[tuple[str, float]]:
    """Retrieve the top k answers for a given query."""
    search_results = vector_search(query)
    logger.info(f"Initial search results: {search_results}")
    reranked_results = rerank_results(query, search_results)

    if not reranked_results:
        return []

    top_k_results = []
    for qa_text, score in reranked_results:
        if score >= RERANKER_CONFIDENCE_THRESHOLD:
            top_k_results.append((qa_text, score))
    
    logger.info("******Top-k results above threshold:")
    for qa_text, score in top_k_results:
        logger.info(f"{score:.4f} -> {qa_text}")
    return top_k_results

import csv
from datetime import datetime

def log_query(query: str, answer: str, score: float):
    """Log the query, answer, and score to a CSV file."""
    with open("data/query_logs.csv", "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([datetime.now(), query, answer, score])


def retrieve(query: str) -> tuple[str, float] | None:
    """Retrieve the best answer for a given query."""
    logger.info(f"Retrieving answer for query: {query}")
    
    if ENABLE_RERANKING:
        top_k_results = retrieve_top_k(query)
    else:
        search_results = vector_search(query)
        logger.info(f"Search results: {search_results}")
        top_k_results = []
        for qa_text, score in search_results:
            if score >= CONFIDENCE_THRESHOLD:
                top_k_results.append((qa_text, score))

    logger.info(f"Top-k results after applying confidence threshold: {top_k_results}")
    if not top_k_results:
        log_query(query, "No answer found", 0.0)
        return None
    
    # Combine all retrieved Q&A pairs into a single context
    context = "\n\n".join([qa for qa, score in top_k_results])
    # For the score, we can take the score of the top result
    top_score = top_k_results[0][1]

    log_query(query, context, top_score)
    return context, top_score

if __name__ == '__main__':
    # Example usage
    if faiss_index is None:
        logger.error("Indexes not found. Please run ingestion.py first.")
    else:
        test_query = "How do I reset my password?"
        result = retrieve(test_query)
        if result:
            answer, score = result
            logger.info(f"Query: {test_query}")
            logger.info(f"Answer: {answer}")
            logger.info(f"Confidence Score: {score}")
