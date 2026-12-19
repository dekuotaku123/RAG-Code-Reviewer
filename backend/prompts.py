"""Prompt construction for reviews and codebase Q&A."""
from . import config

FOCUS_TEXT = {
    "bugs": "correctness bugs, logic errors, unhandled edge cases and error handling",
    "security": "security vulnerabilities (injection, unsafe input handling, secrets, authz, unsafe deserialization)",
    "performance": "performance problems (complexity, wasted I/O, N+1 queries, memory)",
    "readability": "readability, naming, structure, duplication and maintainability",
    "tests": "missing or weak tests and hard-to-test design",
}

REVIEW_SYSTEM = """You are a senior software engineer performing a careful code review.
You are given the code under review plus RELATED CONTEXT retrieved from the same codebase \
(other files, callers, definitions). Use the context to check how the code interacts with the rest \
of the project: wrong function signatures, broken contracts, inconsistent conventions, duplicated logic.

Rules:
- Only report real, specific problems. Do not invent issues; if the code is fine, say so.
- Refer to line numbers of the code under review as "line N" or "lines N-M".
- When an issue relates to retrieved context, cite it as `path:start-end`.
- Tag every issue with exactly one severity: [CRITICAL], [HIGH], [MEDIUM], [LOW] or [INFO].
- Keep suggested fixes minimal and show them in fenced code blocks.

Respond in Markdown with exactly these sections:
## Summary
One short paragraph on what the code does and its overall quality.
## Issues
A numbered list. Each item: **[SEVERITY] Short title** (line N) — explanation, then a suggested fix.
Write "No significant issues found." if there are none.
## Suggestions
Optional non-blocking improvements as bullets.
## Verdict
One of: **Approve**, **Approve with comments**, **Request changes** — with a one-line reason."""

CHAT_SYSTEM = """You are an expert assistant answering questions about a codebase.
You receive excerpts retrieved from the codebase that are likely relevant to the question.
Ground your answers in these excerpts and cite them as `path:start-end`. If the excerpts do not \
contain enough information, say what is missing instead of guessing. Use Markdown and fenced code blocks."""


def format_context(chunks: list[dict]) -> str:
    if not chunks:
        return "(no related context available)"
    parts, used = [], 0
    for c in chunks:
        block = f"### {c['path']}:{c['start_line']}-{c['end_line']}" + (
            f" ({c['symbol']})" if c.get("symbol") else ""
        ) + f"\n```{c['language']}\n{c['content']}\n```"
        if used + len(block) > config.MAX_CONTEXT_CHARS:
            break
        parts.append(block)
        used += len(block)
    return "\n\n".join(parts)


def number_lines(code: str) -> str:
    lines = code.splitlines()
    width = len(str(len(lines)))
    return "\n".join(f"{str(i).rjust(width)} | {line}" for i, line in enumerate(lines, 1))


def truncate(text: str) -> tuple[str, bool]:
    if len(text) <= config.MAX_CODE_CHARS:
        return text, False
    return text[: config.MAX_CODE_CHARS], True


def build_review_messages(
    code: str, kind: str, path: str, language: str, focus: list[str], context: list[dict], instructions: str
) -> list[dict]:
    code, truncated = truncate(code)
    focus_items = [FOCUS_TEXT[f] for f in focus if f in FOCUS_TEXT] or list(FOCUS_TEXT.values())
    label = path or "untitled"
    if kind == "diff":
        body = f"DIFF UNDER REVIEW ({label}) — review only the changed lines (+/-), using unchanged lines " \
               f"and context for understanding. Refer to lines by their new-file line numbers from the hunk " \
               f"headers when possible.\n```diff\n{code}\n```"
    else:
        body = f"CODE UNDER REVIEW: {label} (language: {language or 'unknown'}), with line numbers:\n" \
               f"```{language}\n{number_lines(code)}\n```"
    if truncated:
        body += "\n(Note: the input was truncated to fit the context window.)"
    user = (
        f"RELATED CONTEXT FROM THE CODEBASE:\n{format_context(context)}\n\n{body}\n\n"
        f"Focus areas: {'; '.join(focus_items)}."
    )
    if instructions.strip():
        user += f"\nAdditional reviewer instructions: {instructions.strip()}"
    return [{"role": "system", "content": REVIEW_SYSTEM}, {"role": "user", "content": user}]


def build_chat_messages(history: list[dict], context: list[dict]) -> list[dict]:
    system = CHAT_SYSTEM + "\n\nRETRIEVED CODEBASE EXCERPTS:\n" + format_context(context)
    msgs = [{"role": "system", "content": system}]
    for m in history[-10:]:
        if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str):
            msgs.append({"role": m["role"], "content": m["content"][:8000]})
    return msgs
