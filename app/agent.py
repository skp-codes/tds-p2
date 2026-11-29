"""The solver: ask the LLM for Python, run it, feed errors back, repeat until the deadline."""
import json
import re
import time

from . import llm
from .sandbox import run_python

SYSTEM = """You are a data analyst who answers by writing one complete Python script.
Available in the script:
- FILES: dict of attachment name -> local file path
- PAGE: dict with keys url, text, html, links for a rendered web page (or None)
- png_data_uri(fig, max_bytes=100000) -> base64 PNG data URI under the size limit
- plot_scatter(df, x, y, title=None) -> data URI of a scatterplot with a dotted red regression line
- render(url) -> dict(url, text, html, links) of a page after its JavaScript runs (headless browser)
- download(url, name=None) -> local path of a downloaded file (CSV, PDF, audio, etc.)
- absolute(url) -> url resolved against the current page's address
- transcribe(path) -> text spoken in an audio file (use it for any audio: mp3, wav, opus, m4a)
- ask_llm(prompt) -> an LLM's text reply, e.g. to interpret messy text or extract a value
Libraries: pandas, numpy, duckdb, httpx, bs4, matplotlib, scipy, sklearn, pypdf (import what you use).
Rules:
- Set a variable ANSWER to exactly what the question asks for (number, string, bool, list or dict).
  If the question asks for a JSON array or object with a given shape, ANSWER must have that shape.
- Use render() for any web page you need to read, because pages often build their content with
  JavaScript and a plain download returns an empty shell. Use download() for data files.
- Links on the page may be relative: pass them through absolute() first.
- NEVER submit, POST or send the answer anywhere. Only compute ANSWER; the app submits it.
- Don't print large data.
- Return only the script in one ```python block. No explanation."""

CODE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.S)


def extract_code(text: str) -> str:
    m = CODE_RE.search(text)
    return m.group(1) if m else text


def describe_files(files: dict) -> str:
    lines = []
    for name, path in files.items():
        preview = ""
        if name.lower().endswith((".csv", ".txt", ".json", ".md", ".tsv")):
            try:
                with open(path, errors="replace") as f:
                    preview = f.read(1500)
            except OSError:
                pass
        lines.append(f"- {name}" + (f"\n  first lines:\n{preview}" if preview else ""))
    return "\n".join(lines) or "(none)"


async def solve(question: str, files: dict, page: dict | None, deadline: float, log: list) -> object:
    """Return the best answer found before `deadline` (a time.monotonic() value)."""
    context = f"QUESTION:\n{question}\n\nATTACHED FILES:\n{describe_files(files)}"
    if page:
        context += f"\n\nPAGE URL: {page['url']}\nPAGE TEXT (truncated):\n{page['text'][:6000]}"
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": context}]
    attempt = 0
    while time.monotonic() < deadline - 10:
        attempt += 1
        left = deadline - time.monotonic()
        reply = await llm.chat(messages, timeout=min(60, max(10, left - 20)))
        code = extract_code(reply)
        result = await run_python(code, files, page, timeout=min(60, max(5, deadline - time.monotonic() - 5)))
        log.append({"attempt": attempt, "ok": result["ok"], "error": result.get("error", "")[:500]})
        if result["ok"]:
            return result["answer"]
        # Keep only the latest failed attempt, so the conversation doesn't grow on every retry.
        messages = messages[:2] + [
            {"role": "assistant", "content": reply},
            {"role": "user", "content": f"The script failed (attempt {attempt}):\n{result['error'][-1500:]}\n"
                                        "Fix it and return the full script."},
        ]
    return None


def find_submit_url(page: dict) -> str | None:
    """Look for a submit endpoint mentioned on the quiz page (never hardcode it)."""
    candidates = re.findall(r"https?://[^\s\"'<>)]+", page["text"] + " " + page["html"]) + page["links"]
    for url in candidates:
        if "submit" in url.lower():
            return url.rstrip(".,;")
    return None


def submittable(answer):
    """Quiz servers reject a blank answer as 'missing', which can stop the chain. Send a placeholder instead."""
    if answer is None or (isinstance(answer, str) and not answer.strip()):
        return "unknown"
    return answer


def to_json_safe(answer):
    try:
        json.dumps(answer)
        return answer
    except TypeError:
        return str(answer)
