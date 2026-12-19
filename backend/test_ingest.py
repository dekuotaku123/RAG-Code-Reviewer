import pytest
from backend.ingest import (
    _decode,
    _norm,
    _strip_common_root,
    collect_from_pairs,
    validate_repo_url,
    collect_from_zip,
)
import io
import zipfile


def test_decode_valid_and_binary():
    assert _decode(b"Hello World") == "Hello World"
    assert _decode(b"\x00\x01\x02\x03\x04\x05\x06\x07" + b"a" * 8000) is None


def test_norm_path():
    assert _norm("\\path\\to\\file.py") == "path/to/file.py"
    assert _norm("./relative/../path/./file.py") == "path/file.py"


def test_strip_common_root():
    files = [
        ("repo-master/main.py", "print(1)"),
        ("repo-master/utils/helper.py", "print(2)"),
    ]
    stripped = _strip_common_root(files)
    assert stripped[0][0] == "main.py"
    assert stripped[1][0] == "utils/helper.py"


def test_collect_from_pairs():
    pairs = [
        ("main.py", b"print('hello')"),
        (".git/config", b"ignored"),
        ("app.min.js", b"minified"),
    ]
    files, skipped = collect_from_pairs(pairs)
    assert len(files) == 1
    assert files[0][0] == "main.py"
    assert skipped == 2


def test_validate_repo_url():
    valid = "https://github.com/owner/repo"
    assert validate_repo_url(valid) == valid

    with pytest.raises(ValueError):
        validate_repo_url("http://github.com/owner/repo")
    with pytest.raises(ValueError):
        validate_repo_url("git@github.com:owner/repo.git")
    with pytest.raises(ValueError):
        validate_repo_url("https://user:pass@github.com/owner/repo")


def test_collect_from_zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("myproject/main.py", "print('zip')")
        zf.writestr("myproject/README.md", "# Readme")
    
    files, skipped = collect_from_zip(buf.getvalue())
    assert len(files) == 2
    assert files[0][0] == "main.py"
    assert files[1][0] == "README.md"
