import pytest
from pathlib import Path
import io
import zipfile
from unittest.mock import patch, MagicMock

from backend.ingest import (
    _decode,
    _norm,
    _strip_common_root,
    collect_from_pairs,
    collect_from_zip,
    collect_from_dir,
    validate_repo_url,
    index_files,
    now,
)
from backend import config


def test_now_format():
    ts = now()
    assert isinstance(ts, str)
    assert len(ts) > 0


def test_decode():
    # Valid utf-8
    assert _decode("hello world".encode("utf-8")) == "hello world"
    # Binary with null bytes
    assert _decode(b"\x00\x01\x02\x03\x04\x05\x06\x07" + b"a" * 8000) is None


def test_norm():
    assert _norm("a/b/../c//d") == "a/c/d"
    assert _norm("\\windows\\path\\file.py") == "windows/path/file.py"


def test_strip_common_root():
    files = [("repo-main/src/main.py", "print(1)"), ("repo-main/README.md", "# Hi")]
    stripped = _strip_common_root(files)
    assert stripped == [("src/main.py", "print(1)"), ("README.md", "# Hi")]

    single = [("main.py", "print(1)")]
    assert _strip_common_root(single) == single


def test_collect_from_pairs():
    pairs = [
        ("main.py", b"print('hello')"),
        ("node_modules/bad.js", b"console.log('bad')"),
        ("binary.bin", b"\x00\x01\x02\x03" + b"a" * 8000),
    ]
    files, skipped = collect_from_pairs(pairs)
    assert files == [("main.py", "print('hello')")]
    assert skipped == 2


def test_collect_from_zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("project/main.py", "print('zip')")
        zf.writestr("project/node_modules/ignore.js", "console.log()")
    data = buf.getvalue()

    files, skipped = collect_from_zip(data)
    assert files == [("main.py", "print('zip')")]


def test_validate_repo_url():
    valid = "https://github.com/owner/repo"
    assert validate_repo_url(valid) == valid

    with pytest.raises(ValueError):
        validate_repo_url("http://github.com/owner/repo")
    with pytest.raises(ValueError):
        validate_repo_url("https://user@github.com/owner/repo")
    with pytest.raises(ValueError):
        validate_repo_url("not-a-url")


@patch("backend.db.connect")
@patch("backend.llm.embedding_available", return_value=False)
@patch("backend.retriever.invalidate")
def test_index_files(mock_invalidate, mock_embed_avail, mock_db_connect):
    mock_conn = MagicMock()
    mock_db_connect.return_value.__enter__.return_value = mock_conn
    mock_conn.execute.return_value.lastrowid = 1

    files = [("main.py", "def foo(): pass")]
    res = index_files("proj-1", files, embed_model="")

    assert res["files"] == 1
    assert res["chunks"] >= 1
    assert res["embeddings"] is False
    mock_invalidate.assert_called_once_with("proj-1")
    mock_conn.execute.assert_called()
