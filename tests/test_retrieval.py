
import pytest
from unittest.mock import patch
from retrieval import retrieve

@pytest.fixture
def mock_retrieval_dependencies():
    with patch('retrieval.vector_search') as mock_vector_search, \
         patch('retrieval.rerank_results') as mock_rerank_results:
        yield mock_vector_search, mock_rerank_results

def test_retrieve_success(mock_retrieval_dependencies):
    mock_vector_search, mock_rerank_results = mock_retrieval_dependencies
    mock_vector_search.return_value = [("Q: q1\nA: a1", 0.9), ("Q: q2\nA: a2", 0.8)]
    mock_rerank_results.return_value = [("Q: q1\nA: a1", 0.95), ("Q: q2\nA: a2", 0.85)]

    with patch('retrieval.ENABLE_RERANKING', True), patch('retrieval.RERANKER_CONFIDENCE_THRESHOLD', 0.8):
        context, score = retrieve("query")
        assert context == "Q: q1\nA: a1\n\nQ: q2\nA: a2"
        assert score == 0.95

def test_retrieve_low_confidence(mock_retrieval_dependencies):
    mock_vector_search, mock_rerank_results = mock_retrieval_dependencies
    mock_vector_search.return_value = [("Q: q1\nA: a1", 0.9), ("Q: q2\nA: a2", 0.8)]
    mock_rerank_results.return_value = [("Q: q1\nA: a1", 0.3), ("Q: q2\nA: a2", 0.2)]

    with patch('retrieval.ENABLE_RERANKING', True), patch('retrieval.CONFIDENCE_THRESHOLD', 0.4):
        result = retrieve("query")
        assert result is None

def test_retrieve_no_results(mock_retrieval_dependencies):
    mock_vector_search, mock_rerank_results = mock_retrieval_dependencies
    mock_vector_search.return_value = []
    mock_rerank_results.return_value = []

    result = retrieve("query")
    assert result is None
