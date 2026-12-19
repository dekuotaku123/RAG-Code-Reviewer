import sqlite3
import pytest
from backend import db, config

def test_init_db(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "test.db")
    db.init_db()
    assert (tmp_path / "data" / "test.db").exists()
    with db.connect() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='projects'")
        assert cursor.fetchone() is not None

def test_connect_commit_and_query(tmp_path, monkeypatch):
    db_path = tmp_path / "test.db"
    monkeypatch.setattr(config, "DB_PATH", db_path)
    with db.connect() as conn:
        conn.executescript(db.SCHEMA)
        conn.execute("INSERT INTO projects (id, name, created_at, updated_at) VALUES (?, ?, ?, ?)", ("p1", "Test Project", "2023-01-01", "2023-01-01"))
    with db.connect() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id = ?", ("p1",)).fetchone()
        assert row is not None
        assert row["name"] == "Test Project"

def test_connect_rollback_on_exception(tmp_path, monkeypatch):
    db_path = tmp_path / "test.db"
    monkeypatch.setattr(config, "DB_PATH", db_path)
    with db.connect() as conn:
        conn.executescript(db.SCHEMA)

    with pytest.raises(ValueError):
        with db.connect() as conn:
            conn.execute("INSERT INTO projects (id, name, created_at, updated_at) VALUES (?, ?, ?, ?)", ("p2", "Another Project", "2023-01-01", "2023-01-01"))
            raise ValueError("Something went wrong")

    with db.connect() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id = ?", ("p2",)).fetchone()
        assert row is None

def test_foreign_key_constraint(tmp_path, monkeypatch):
    db_path = tmp_path / "test.db"
    monkeypatch.setattr(config, "DB_PATH", db_path)
    with db.connect() as conn:
        conn.executescript(db.SCHEMA)

    with pytest.raises(sqlite3.IntegrityError):
        with db.connect() as conn:
            conn.execute(
                "INSERT INTO files (project_id, path, language, content, size) VALUES (?, ?, ?, ?, ?)",
                ("nonexistent", "main.py", "python", "print('hi')", 10)
            )
