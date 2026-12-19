import pytest
from backend.chunker import (
    detect_language,
    should_skip,
    chunk_file,
    Chunk,
)


def test_detect_language_valid_extensions():
    assert detect_language("main.py") == "python"
    assert detect_language("script.JS") == "javascript"
    assert detect_language("Dockerfile") == "dockerfile"
    assert detect_language("CMakeLists.txt") == "cmake"
    assert detect_language("unknown.extension") is None


def test_detect_language_paths():
    assert detect_language("path/to/nested/file.rs") == "rust"
    assert detect_language("\\Windows\\Path\\file.go") == "go"


def test_should_skip():
    assert should_skip(".git/config") is True
    assert should_skip("node_modules/pkg/index.js") is True
    assert should_skip("src/package-lock.json") is True
    assert should_skip("app.min.js") is True
    assert should_skip("docs/readme.txt") is False
    assert should_skip("unknown_file.xyz") is True


def test_chunk_file_empty():
    assert chunk_file("empty.py", "", "python") == []
    assert chunk_file("spaces.py", "   \n   ", "python") == []


def test_chunk_file_python_boundaries():
    text = (
        "import os\n"
        "\n"
        "class MyClass:\n"
        "    def method_one(self):\n"
        "        pass\n"
        "\n"
        "def global_func():\n"
        "    return 42\n"
    )
    chunks = chunk_file("test.py", text, "python", max_lines=60, overlap=8)
    assert len(chunks) > 0
    symbols = {c.symbol for c in chunks}
    assert "MyClass" in symbols or "method_one" in symbols or "global_func" in symbols


def test_chunk_file_oversized_splitting():
    lines = [f"def func_{i}():\n    pass\n" for i in range(50)]
    text = "\n".join(lines)
    chunks = chunk_file("big.py", text, "python", max_lines=10, overlap=2)
    assert len(chunks) > 1


def test_chunk_file_javascript_boundaries():
    text = (
        "export function foo() {\n"
        "    return 'bar';\n"
        "}\n"
        "const arrowFunc = () => {\n"
        "    return true;\n"
        "};\n"
    )
    chunks = chunk_file("app.js", text, "javascript", max_lines=60, overlap=8)
    assert len(chunks) > 0
    symbols = {c.symbol for c in chunks}
    assert "foo" in symbols or "arrowFunc" in symbols
