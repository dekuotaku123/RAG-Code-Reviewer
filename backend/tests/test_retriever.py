import pytest
from unittest.mock import patch, MagicMock
from array import array
from backend.retriever import tokenize, BM25, invalidate, search


def test_tokenize():
    text = "def calculateTotal(userId_val: int) -> int: return userId_val"
    tokens = tokenize(text)
    # Check that identifiers and subwords are captured and stopwords are filtered
    assert "calculatetotal" in tokens
    assert "userid_val" in tokens
    assert "int" not in tokens  # 'int' is a stopword
    assert "return" not in tokens  # 'return' is a stopword


def test_bm25_search():
    docs = [
        tokenize("def hello_world(): print('hello')"),
        tokenize("def compute_sum(a, b): return a + b"),
        tokenize("class Greeter: def greet(self): pass"),
    ]
    bm25 = BM25(docs)
    results = bm25.search(tokenize("compute sum"), k=2)
    assert len(results) > 0
    top_doc_idx, score = results[0]
    assert top_doc_idx == 1  # Should match the second doc best
    assert score > 0


def test_bm25_empty_query():
    docs = [tokenize("some content")]
    bm25 = BM25(docs)
    assert bm25.search([], k=5) == []
    assert bm25.search(["nonexistentterm"], k=5) == []


def test_invalidate():
    # Should not raise any error
    invalidate("proj-nonexistent")


@patch("backend.db.connect")
def test_search_missing_project(mock_db_connect):
    mock_conn = MagicMock()
    mock_db_connect.return_value.__enter__.return_value = mock_conn
    mock_conn.execute.return_value.fetchone.return_value = None

    res = search("proj-missing", "query")
    assert res == []


@patch("backend.db.connect")
@patch("backend.llm.embed_sync")
def test_search_with_embeddings(mock_embed_sync, mock_db_connect):
    mock_conn = MagicMock()
    mock_db_connect.return_value.__enter__.return_value = mock_conn
    # Mock project record
    mock_conn.execute.return_value.fetchone.return_value = {
        "updated_at": "2023-01-01T00:00:00",
        "embed_model": "test-model",
    }
    vec = array("f", [0.1, 0.2, 0.3])
    # Mock chunk records
    mock_conn.execute.return_value.fetchall.return_value = [
        {
            "id": 1,
            "path": "app.py",
            "language": "python",
            "start_line": 1,
            "end_line": 5,
            "symbol": "foo",
            "content": "def foo(): pass",
            "embedding": vec.tobytes(),
        }
    ]
    mock_embed_sync.return_value = [[0.1, 0.2, 0.3]]

    res = search("proj-1", "foo", k=1, exclude_path="other.py")
    assert len(res) == 1
    assert res[0]["id"] == 1
    assert res[0]["path"] == "app.py"

    # Test exclusion path filtering
    res_excluded = search("proj-1", "foo", k=1, exclude_path="app.py")
    assert res_excluded == []
