
import os
import pickle
import pandas as pd
from dotenv import load_dotenv
from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.faiss import FaissVectorStore
from llama_index.core import VectorStoreIndex, StorageContext
import faiss
from rank_bm25 import BM25Okapi
import numpy as np
from llama_index.core.prompts import ChatPromptTemplate
from llama_index.core.llms import ChatMessage

# Load environment variables
load_dotenv()

LLM_PROVIDER = os.getenv("LLM_PROVIDER")
EMBEDDING_MODEL_PROVIDER = os.getenv("EMBEDDING_MODEL_PROVIDER")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

def validate_csv(df: pd.DataFrame) -> bool:
    """Validate the CSV file to ensure it has 'questions' and 'answers' columns."""
    return 'questions' in df.columns and 'answers' in df.columns

def clean_text(text: str) -> str:
    """Clean and normalize text."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = " ".join(text.split())
    # Basic unicode normalization (replace smart quotes)
    text = text.replace("“", '"').replace("”", '"')
    text = text.replace("‘", "'").replace("’", "'")
    return text

from llama_index.llms.openai import OpenAI
from llama_index.llms.ollama import Ollama



from logger import get_logger

logger = get_logger(__name__)

def create_index(df: pd.DataFrame, faiss_index_path: str = "data/faq_index.faiss", bm25_index_path: str = "data/bm25_index.pkl"):
    """Create FAISS and BM25 indexes from the dataframe."""
    logger.info("Creating indexes...")
    if not validate_csv(df):
        raise ValueError("CSV must have 'questions' and 'answers' columns.")

    # Initialize LLM
    if LLM_PROVIDER == "OPENAI":
        llm = OpenAI(model=os.getenv("LARGE_LANGUAGE_MODEL_NAME", "gpt-4o"), api_key=OPENAI_API_KEY)
    elif LLM_PROVIDER == "OLLAMA":
        try:
            llm = Ollama(model="gpt-oss:20b")
        except Exception as e:
            raise ValueError(f"Failed to initialize Ollama: {e}. Ensure the Ollama server is running and the model is available.")
    else:
        raise ValueError(f"Invalid LLM_PROVIDER: {LLM_PROVIDER}. Must be 'OPENAI' or 'OLLAMA'.")

    # Clean and preprocess data
    df['questions'] = df['questions'].apply(clean_text)
    df['answers'] = df['answers'].apply(clean_text)

    # Create documents in "Q: ... A: ..." format
    qa_documents = [f"Q: {row['questions']}\nA: {row['answers']}" for i, row in df.iterrows()]
    documents = [Document(text=qa) for qa in qa_documents]
    
    # Initialize embedding model
    if EMBEDDING_MODEL_PROVIDER == "OPENAI":
        embed_model = OpenAIEmbedding(model=EMBEDDING_MODEL_NAME, api_key=OPENAI_API_KEY)
    else:
        embed_model = OllamaEmbedding(model_name=EMBEDDING_MODEL_NAME)

    logger.info("Generating embeddings and creating indexes...")
    # Create FAISS index
    d = len(embed_model.get_text_embedding("test")) # Get embedding dimension
    faiss_index = faiss.IndexFlatL2(d)
    vector_store = FaissVectorStore(faiss_index=faiss_index)
    logger.info(f"Embedding dimension: {d}")
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_documents(
        documents, storage_context=storage_context, embed_model=embed_model
    )
    logger.info(f"FAISS index created with {faiss_index.ntotal} vectors.")

    logger.info(f"FAISS index saving to {faiss_index_path}")
    faiss.write_index(faiss_index, faiss_index_path)
    

    
    # Save the documents for reranking
    with open("data/documents.pkl", "wb") as f:
        pickle.dump(documents, f)
    logger.info("Documents saved to data/documents.pkl")

if __name__ == '__main__':
    # Example usage
    try:
        df = pd.read_csv("faq.csv")
        create_index(df)
        logger.info("Successfully created indexes.")
    except FileNotFoundError:
        logger.error("faq.csv not found. Please provide a CSV file with 'questions' and 'answers' columns.")
    except ValueError as e:
        logger.error(f"Error: {e}")

