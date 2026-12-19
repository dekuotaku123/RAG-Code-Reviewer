from backend import prompts, config

def test_format_context_empty():
    assert prompts.format_context([]) == "(no related context available)"

def test_format_context_with_chunks(monkeypatch):
    monkeypatch.setattr(config, "MAX_CONTEXT_CHARS", 1000)
    chunks = [
        {
            "path": "file1.py",
            "start_line": 1,
            "end_line": 10,
            "symbol": "foo",
            "language": "python",
            "content": "def foo(): pass"
        }
    ]
    formatted = prompts.format_context(chunks)
    assert "### file1.py:1-10 (foo)" in formatted
    assert "def foo(): pass" in formatted

def test_number_lines():
    code = "line1\nline2"
    numbered = prompts.number_lines(code)
    assert "1 | line1" in numbered
    assert "2 | line2" in numbered

def test_truncate(monkeypatch):
    monkeypatch.setattr(config, "MAX_CODE_CHARS", 5)
    text, truncated = prompts.truncate("hello world")
    assert text == "hello"
    assert truncated is True

    text2, truncated2 = prompts.truncate("hi")
    assert text2 == "hi"
    assert truncated2 is False

def test_build_review_messages():
    msgs = prompts.build_review_messages(
        code="print(1)",
        kind="code",
        path="test.py",
        language="python",
        focus=["bugs"],
        context=[],
        instructions="Be strict"
    )
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert "correctness bugs" in msgs[1]["content"]
    assert "Additional reviewer instructions: Be strict" in msgs[1]["content"]

def test_build_chat_messages():
    history = [
        {"role": "user", "content": "How does this work?"},
        {"role": "assistant", "content": "It works well."}
    ]
    msgs = prompts.build_chat_messages(history, [])
    assert len(msgs) == 3
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
    assert msgs[2]["role"] == "assistant"
