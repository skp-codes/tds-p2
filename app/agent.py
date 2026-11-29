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
  A number must be an int or float, never a string. Never answer with a value copied from the
  question itself (such as a cutoff) unless the question asks for exactly that.
- Read the LINKS, MEDIA and LINKED PAGE sections: the data you need is usually there, not in the page text.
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


DATA_EXT = (".csv", ".json", ".pdf", ".xlsx", ".xls", ".zip", ".mp3", ".wav", ".opus", ".ogg", ".m4a",
            ".mp4", ".webm", ".png", ".jpg", ".jpeg", ".gif", ".txt", ".parquet", ".tsv")


def describe_page(page: dict) -> str:
    """Everything on the page the model needs: visible text, every link with its address,
    media sources (audio, images) and the text of linked pages the app already opened."""
    out = f"\n\nPAGE URL: {page['url']}\nPAGE TEXT:\n{page['text'][:6000]}"
    anchors = page.get("anchors") or [{"text": "", "href": h} for h in page.get("links", [])]
    if anchors:
        out += "\n\nLINKS ON THE PAGE (text -> address):\n" + "\n".join(
            f"- {a['text'] or '(no text)'} -> {a['href']}" for a in anchors[:40])
    if page.get("media"):
        out += "\n\nMEDIA ON THE PAGE (download it; use transcribe() for audio):\n" + "\n".join(
            f"- <{m['tag']}> {m['src']}" for m in page["media"][:20])
    for sub in page.get("linked", []):
        out += f"\n\nLINKED PAGE {sub['url']} (already opened for you; its text after JavaScript ran):\n{sub['text'][:3000]}"
    return out


def pages_to_open(page: dict, limit: int = 3) -> list[str]:
    """Same-site pages the question points to (relative paths in the text and links),
    excluding submit endpoints, the page itself and data files."""
    from urllib.parse import urljoin, urlparse
    base = page["url"]
    host = urlparse(base).netloc
    found = []
    for path in re.findall(r"(?<![\w/:.])(/[A-Za-z0-9][\w\-./]*(?:\?[^\s\"'<>)]*)?)", page["text"]):
        found.append(urljoin(base, path.rstrip(".,;)")))
    found += page.get("links", [])
    picked = []
    for u in found:
        p = urlparse(u)
        if (p.netloc == host and u.split("#")[0] != base and "submit" not in u.lower()
                and not p.path.lower().endswith(DATA_EXT) and u not in picked):
            picked.append(u)
    return picked[:limit]


async def solve(question: str, files: dict, page: dict | None, deadline: float, log: list) -> object:
    """Return the best answer found before `deadline` (a time.monotonic() value)."""
    context = f"QUESTION:\n{question}\n\nATTACHED FILES:\n{describe_files(files)}"
    if page:
        context += describe_page(page)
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
