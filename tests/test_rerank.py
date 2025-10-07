
import pytest
from unittest.mock import patch, MagicMock
from retrieval import rerank_results

@pytest.fixture
def mock_cross_encoder():
    with patch('retrieval.reranker') as mock_encoder:
        yield mock_encoder

import pytest
from unittest.mock import patch
from retrieval import rerank_results

@pytest.fixture
def mock_cross_encoder():
    with patch('retrieval.reranker') as mock_encoder:
        yield mock_encoder

def test_rerank_results_success(mock_cross_encoder):
    mock_cross_encoder.predict.return_value = [0.1, 0.9, 0.5]
    search_results = [
        ("What is the capital of France?", 0.8),
        ("What is the highest mountain in the world?", 0.7),
        ("Who wrote 'To Kill a Mockingbird'?", 0.6)
    ]
    
    reranked = rerank_results("query", search_results)
    
    assert reranked == [
        ("What is the highest mountain in the world?", 0.9),
        ("Who wrote 'To Kill a Mockingbird'?", 0.5),
        ("What is the capital of France?", 0.1)
    ]
    mock_cross_encoder.predict.assert_called_once_with([
        ["query", "What is the capital of France?"],
        ["query", "What is the highest mountain in the world?"],
        ["query", "Who wrote 'To Kill a Mockingbird'?"]
    ])

def test_rerank_results_empty_input():
    reranked = rerank_results("query", [])
    assert reranked == []
