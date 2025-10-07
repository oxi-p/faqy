
import os
from dotenv import load_dotenv
from retrieval import retrieve

from llama_index.llms.openai import OpenAI
from llama_index.llms.ollama import Ollama

# Load environment variables
load_dotenv()

LLM_PROVIDER = os.getenv("LLM_PROVIDER")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Initialize LLM
if LLM_PROVIDER == "OPENAI":
    llm = OpenAI(model=os.getenv("LARGE_LANGUAGE_MODEL_NAME", "gpt-4o"), api_key=OPENAI_API_KEY)
else:
    llm = Ollama(model="gpt-oss:20b")

def get_answer(query: str) -> tuple[str, float] | None:
    """Get the answer for a given query."""
    result = retrieve(query)
    if result:
        retrieved_context, score = result
        
        if not retrieved_context:
            return "I don't know.", 0.0

        prompt = f"""
        You are an expert at extracting information. Your task is to answer the "New Question" using ONLY the provided "Question and Answer Samples".

        Carefully read the "Question and Answer Samples" and find the answer to the "New Question". The answer to the "New Question" might be in a sample with a slightly different question. You should be able to understand the semantic meaning of the questions.

        Do not use any of your own knowledge to formulate the answer. Your answer MUST be based solely on the provided samples.

        If you cannot find an answer to the "New Question" in the "Question and Answer Samples", you MUST respond with "don't know". Do not try to guess or make up an answer.

        Question and Answer Samples:
        {retrieved_context}
        
        New Question: {query}
        
        Answer:
        """
        
        response = llm.complete(prompt)
        final_answer = response.text.strip()
        logger.info(f"Context passed to the final LLM call:\n{retrieved_context}")
        
        return final_answer, score
        
    return None

from logger import get_logger

logger = get_logger(__name__)

if __name__ == '__main__':
    # Example usage
    test_query = "How do I reset my password?"
    result = get_answer(test_query)
    if result:
        retrieved_answer, score = result
        logger.info(f"Query: {test_query}")
        logger.info(f"Answer: {retrieved_answer}")
        logger.info(f"Confidence Score: {score}")
