import pytest
from backend.retriever import tokenize, BM25, search, invalidate, _cache


def test_tokenize_basic():
    tokens = tokenize("def calculate_total_amount(userScore):
    return userScore + 10")
    assert "calculate" in tokens
    assert "total" in tokens
    assert "amount" in tokens
    assert "userscore" in tokens
    assert "def" not in tokens  # Stopword
    assert "+" not in tokens


def test_bm25_search():
    docs = [
        tokenize("def python_function(): pass"),
        tokenize("def javascript_function(): function foo() {}"),
        tokenize("class DatabaseConnection: pass"),
    ]
    bm25 = BM25(docs, k1=1.4, b=0.75)
    results = bm25.search(tokenize("python_function"), k=2)
    assert len(results) > 0
    assert results[0][0] == 0


def test_bm25_empty_query():
    docs = [tokenize("hello world")]
    bm25 = BM25(docs)
    assert bm25.search([], k=5) == []
    assert bm25.search(tokenize("the and a"), k=5) == []


def test_retriever_search_empty_index(monkeypatch):
    class MockCursor:
        def fetchone(self):
            return {"updated_at": "2023-01-01T00:00:00", "embed_model": ""}
        def fetchall(self):
            return []

    class MockConnection:
        def execute(self, *args, **kwargs):
            return MockCursor()
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass

    monkeypatch.setattr("backend.db.connect", lambda: MockConnection())
    invalidate("proj_empty")
    res = search("proj_empty", "query")
    assert res == []
