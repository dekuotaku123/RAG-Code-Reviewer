import pytest
from fastapi.testclient import TestClient
from backend.main import app
from backend import db, ingest

@pytest.fixture(autouse=True)
def setup_test_db(tmp_path, monkeypatch):
    db_file = tmp_path / "test.db"
    monkeypatch.setattr(db, "DB_PATH", db_file)
    db.init_db()

client = TestClient(app)

def test_health_endpoint(monkeypatch):
    async def mock_health():
        return {"ok": True, "models": ["llama3", "nomic-embed-text"]}

    monkeypatch.setattr("backend.llm.health", mock_health)
    monkeypatch.setattr("backend.config.LLM_MODEL", "llama3")
    monkeypatch.setattr("backend.config.EMBED_MODEL", "nomic-embed-text")

    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["ollama"] is True
    assert data["llm_available"] is True
    assert data["embed_available"] is True

def test_projects_crud():
    # List empty
    resp = client.get("/api/projects")
    assert resp.status_code == 200
    assert resp.json() == []

    # Create project
    resp = client.post("/api/projects", json={"name": "Test Project"})
    assert resp.status_code == 200
    proj = resp.json()
    assert proj["name"] == "Test Project"
    pid = proj["id"]

    # Get project
    resp = client.get(f"/api/projects/{pid}")
    assert resp.status_code == 200
    assert resp.json()["id"] == pid

    # Delete project
    resp = client.delete(f"/api/projects/{pid}")
    assert resp.status_code == 200
    assert resp.json()["deleted"] == pid

    # Get missing project
    resp = client.get(f"/api/projects/{pid}")
    assert resp.status_code == 404

def test_file_endpoints_not_found():
    resp = client.get("/api/projects/nonexistent/files")
    assert resp.status_code == 404

def test_review_missing_project():
    # Review code without project_id should work or fail appropriately
    def mock_stream(*args, **kwargs):
        async def gen():
            yield ("token", "Looks good")
        return gen()

    # We test a basic request submission
    response = client.post("/api/review", json={"code": "print('hello')"})
    # StreamingResponse returns 200
    assert response.status_code == 200
