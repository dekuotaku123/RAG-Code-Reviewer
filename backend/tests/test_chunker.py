import pytest
from backend.chunker import (
    detect_language,
    should_skip,
    chunk_file,
    Chunk,
)


def test_detect_language():
    assert detect_language("main.py") == "python"
    assert detect_language("script.JS") == "javascript"
    assert detect_language("Dockerfile") == "dockerfile"
    assert detect_language("Makefile") == "makefile"
    assert detect_language("unknown.extension") is None
    assert detect_language("nested/path/to/App.java") == "java"


def test_should_skip():
    assert should_skip(".git/config") is True
    assert should_skip("node_modules/lodash/index.js") is True
    assert should_skip("package-lock.json") is True
    assert should_skip("script.min.js") is True
    assert should_skip("unknown.ext") is True
    assert should_skip("src/main.py") is False


def test_chunk_file_empty():
    assert chunk_file("empty.py", "", "python") == []


def test_chunk_file_python():
    code = (
        "class MyClass:\n"
        "    def __init__(self):\n"
        "        pass\n\n"
        "def helper_func():\n"
        "    return True\n"
    )
    chunks = chunk_file("main.py", code, "python", max_lines=60, overlap=8)
    assert len(chunks) >= 1
    assert any(c.symbol == "MyClass" for c in chunks)
    assert any(c.symbol == "helper_func" for c in chunks)


def test_chunk_file_oversized_splitting():
    # Generate code exceeding max_lines to test windowing/overlapping
    lines = [f"def func_{i}():" for i in range(100)]
    lines_str = "\n".join([f"{line}\n    pass" for line in lines])
    chunks = chunk_file("large.py", lines_str, "python", max_lines=20, overlap=5)
    assert len(chunks) > 1
    for chunk in chunks:
        assert isinstance(chunk, Chunk)
        assert chunk.path == "large.py"
        assert chunk.language == "python"
        assert chunk.start_line <= chunk.end_line
