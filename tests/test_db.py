import sqlite3
import pytest
import backend.config as config
import backend.db as db

@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    db_path = data_dir / "app.db"
    monkeypatch.setattr(config, "DATA_DIR", data_dir)
    monkeypatch.setattr(config, "DB_PATH", db_path)
    return db_path

def test_init_db(temp_db):
    db.init_db()
    assert temp_db.exists()
    with db.connect() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = {row[0] for row in cursor.fetchall()}
        assert "projects" in tables
        assert "files" in tables
        assert "chunks" in tables
        assert "reviews" in tables

def test_connect_context_manager_commits_and_rolls_back(temp_db):
    db.init_db()
    with db.connect() as conn:
        conn.execute("INSERT INTO projects (id, name, created_at, updated_at) VALUES (?, ?, ?, ?);", ("p1", "TestProj", "2023-01-01", "2023-01-01"))
    
    with db.connect() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM projects WHERE id=?", ("p1",))
        assert cursor.fetchone() is not None

    # Test rollback on exception
    with pytest.raises(ValueError):
        with db.connect() as conn:
            conn.execute("INSERT INTO projects (id, name, created_at, updated_at) VALUES (?, ?, ?, ?);", ("p2", "TestProj2", "2023-01-01", "2023-01-01"))
            raise ValueError("force rollback")

    with db.connect() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM projects WHERE id=?", ("p2",))
        assert cursor.fetchone() is None

def test_foreign_keys_enforced(temp_db):
    db.init_db()
    with pytest.raises(sqlite3.IntegrityError):
        with db.connect() as conn:
            conn.execute(
                "INSERT INTO files (project_id, path, language, content, size) VALUES (?, ?, ?, ?, ?);",
                ("nonexistent_project", "main.py", "python", "print(1)", 8)
            )
