
import pandas as pd
import pytest
from ingestion import validate_csv, clean_text

def test_clean_text():
    assert clean_text("  Hello World  ") == "hello world"
    assert clean_text("Q: What is the capital of France? A: Paris.") == "q: what is the capital of france? a: paris."
    assert clean_text("It’s a beautiful day.") == "it's a beautiful day."
    assert clean_text("“Smart-quotes” are converted.") == '"smart-quotes" are converted.'

def test_validate_csv_valid():
    df = pd.DataFrame({'questions': ['q1'], 'answers': ['a1']})
    assert validate_csv(df) is True

def test_validate_csv_missing_questions():
    df = pd.DataFrame({'answers': ['a1']})
    assert validate_csv(df) is False

def test_validate_csv_missing_answers():
    df = pd.DataFrame({'questions': ['q1']})
    assert validate_csv(df) is False

def test_validate_csv_empty():
    df = pd.DataFrame()
    assert validate_csv(df) is False
