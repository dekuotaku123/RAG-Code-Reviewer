import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, AsyncMock
from backend.main import app
from backend import db


@pytest.fixture(autouse=True)
def setup_test_db(tmp_path):
    db.DB_PATH = tmp_path / "test.db"
    db.init_db()
    yield


@pytest.fixture
def client():
    return TestClient(app)


def test_health_endpoint(client):
    with patch("backend.llm.health", new=AsyncMock(return_value={"ok": True, "models": ["llama3", "embed-model"]})):
        with patch("backend.config.LLM_MODEL", "llama3"), patch("backend.config.EMBED_MODEL", "embed-model"):
            response = client.get("/api/health")
            assert response.status_code == 200
            data = response.json()
            assert data["ollama"] is True
            assert data["llm_available"] is True
            assert data["embed_available"] is True


def test_projects_crud(client):
    # Create
    res = client.post("/api/projects", json={"name": "My Test Project"})
    assert res.status_code == 200
    project = res.json()
    pid = project["id"]
    assert project["name"] == "My Test Project"

    # List
    res = client.get("/api/projects")
    assert res.status_code == 200
    assert len(res.json()) == 1

    # Get specific
    res = client.get(f"/api/projects/{pid}")
    assert res.status_code == 200
    assert res.json()["id"] == pid

    # Get 404
    res = client.get("/api/projects/nonexistent")
    assert res.status_code == 404

    # Delete
    res = client.delete(f"/api/projects/{pid}")
    assert res.status_code == 200
    assert res.json() == {"deleted": pid}


def test_file_operations_and_search(client):
    # Create project
    pid = client.post("/api/projects", json={"name": "Repo"}).json()["id"]

    # Put file
    with patch("backend.ingest.index_files", return_value={"files": 1, "chunks": 2}):
        res = client.put(f"/api/projects/{pid}/file", json={"path": "main.py", "content": "print(1)"})
        assert res.status_code == 200

    # List files
    res = client.get(f"/api/projects/{pid}/files")
    assert res.status_code == 200
    files = res.json()
    assert len(files) == 1
    assert files[0]["path"] == "main.py"

    # Get file content
    res = client.get(f"/api/projects/{pid}/file", params={"path": "main.py"})
    assert res.status_code == 200
    assert res.json()["content"] == "print(1)"

    # Search
    with patch("backend.retriever.search", return_value=[{"path": "main.py", "start_line": 1, "end_line": 1, "symbol": None, "score": 0.9, "content": "print(1)"}]):
        res = client.get(f"/api/projects/{pid}/search", params={"q": "print"})
        assert res.status_code == 200
        assert len(res.json()) == 1

    # Delete file
    res = client.delete(f"/api/projects/{pid}/file", params={"path": "main.py"})
    assert res.status_code == 200
    assert res.json() == {"deleted": "main.py"}

    # Delete missing file
    res = client.delete(f"/api/projects/{pid}/file", params={"path": "missing.py"})
    assert res.status_code == 404


def test_review_endpoint(client):
    pid = client.post("/api/projects", json={"name": "Repo"}).json()[
        "id"
    ]

    async def mock_stream(*args, **kwargs):
        yield "token", "## Summary\nLooks good."

    with patch("backend.retriever.search", return_value=[]):
        with patch("backend.llm.stream_chat", new=mock_stream):
            res = client.post("/api/review", json={"project_id": pid, "code": "x = 1", "kind": "code", "path": "a.py"})
            assert res.status_code == 200
            assert "event: sources" in res.text
            assert "event: token" in res.text
            assert "event: done" in res.text


def test_chat_endpoint(client):
    pid = client.post("/api/projects", json={"name": "Repo"}).json()[
        "id"
    ]

    async def mock_stream(*args, **kwargs):
        yield "token", "It works."

    with patch("backend.retriever.search", return_value=[]):
        with patch("backend.llm.stream_chat", new=mock_stream):
            res = client.post("/api/chat", json={"project_id": pid, "messages": [{"role": "user", "content": "Help"}]})
            assert res.status_code == 200
            assert "event: sources" in res.text
            assert "event: token" in res.text
            assert "event: done" in res.text


def test_review_history_endpoints(client):
    # List reviews when empty
    res = client.get("/api/reviews")
    assert res.status_code == 200
    assert res.json() == []

    # Manually insert a review into DB
    with db.connect() as conn:
        cur = conn.execute(
            "INSERT INTO reviews(project_id, kind, path, request, response, sources, model, created_at) VALUES (?,?,?,?,?,?,?,?)",
            (None, "code", "main.py", "print(1)", "Approved", "[]", "llama3", "2023-01-01")
        )
        rid = cur.lastrowid

    # Get review detail
    res = client.get(f"/api/reviews/{rid}")
    assert res.status_code == 200
    assert res.json()["response"] == "Approved"

    # Get missing review
    res = client.get("/api/reviews/9999")
    assert res.status_code == 404

    # Delete review
    res = client.delete(f"/api/reviews/{rid}")
    assert res.status_code == 200
    assert res.json() == {"deleted": rid}
