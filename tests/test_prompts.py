from backend import prompts, config


def test_format_context_empty():
    assert prompts.format_context([]) == "(no related context available)"


def test_format_context_normal():
    chunks = [
        {
            "path": "file.py",
            "start_line": 1,
            "end_line": 5,
            "symbol": "foo",
            "language": "python",
            "content": "print('hello')"
        }
    ]
    formatted = prompts.format_context(chunks)
    assert "### file.py:1-5 (foo)" in formatted
    assert "```python" in formatted
    assert "print('hello')" in formatted


def test_number_lines():
    code = "line1\nline2"
    numbered = prompts.number_lines(code)
    assert "1 | line1" in numbered
    assert "2 | line2" in numbered


def test_truncate():
    original_max = config.MAX_CODE_CHARS
    try:
        config.MAX_CODE_CHARS = 5
        text, truncated = prompts.truncate("hello world")
        assert text == "hello"
        assert truncated is True

        text2, truncated2 = prompts.truncate("hi")
        assert text2 == "hi"
        assert truncated2 is False
    finally:
        config.MAX_CODE_CHARS = original_max


def test_build_review_messages_code():
    msgs = prompts.build_review_messages(
        code="x = 1",
        kind="code",
        path="app.py",
        language="python",
        focus=["bugs"],
        context=[],
        instructions="Be strict"
    )
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
    assert "CODE UNDER REVIEW: app.py" in msgs[1]["content"]
    assert "Focus areas: correctness bugs" in msgs[1]["content"]
    assert "Additional reviewer instructions: Be strict" in msgs[1]["content"]


def test_build_review_messages_diff():
    msgs = prompts.build_review_messages(
        code="+x = 1",
        kind="diff",
        path="app.py",
        language="python",
        focus=[],
        context=[],
        instructions=""
    )
    assert "DIFF UNDER REVIEW (app.py)" in msgs[1]["content"]
    assert "```diff" in msgs[1]["content"]


def test_build_chat_messages():
    history = [
        {"role": "user", "content": "What does this do?"},
        {"role": "assistant", "content": "It computes stuff."},
        {"role": "other", "content": "ignored"}
    ]
    context = [
        {
            "path": "utils.py",
            "start_line": 10,
            "end_line": 15,
            "symbol": "bar",
            "language": "python",
            "content": "return 42"
        }
    ]
    msgs = prompts.build_chat_messages(history, context)
    assert len(msgs) == 3
    assert msgs[0]["role"] == "system"
    assert "RETRIEVED CODEBASE EXCERPTS" in msgs[0]["content"]
    assert msgs[1]["role"] == "user"
    assert msgs[1]["content"] == "What does this do?"
    assert msgs[2]["role"] == "assistant"
    assert msgs[2]["content"] == "It computes stuff."
