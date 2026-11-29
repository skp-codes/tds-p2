"""Run LLM-written Python in a separate process with a time limit.

The script gets FILES (name -> local path), PAGE (rendered page dict or None) and helpers,
and must set a variable called ANSWER. Run this only inside a container you don't mind losing.
"""
import asyncio
import json
import os
import sys
import tempfile
import textwrap

PRELUDE = textwrap.dedent('''
    import json, base64, io, os, re, sys
    FILES = json.loads(os.environ["P2_FILES"])
    PAGE = json.loads(open(os.environ["P2_PAGE"]).read()) if os.environ.get("P2_PAGE") else None

    def png_data_uri(fig, max_bytes=100_000):
        """Save a matplotlib figure as a base64 PNG data URI, shrinking it until it fits."""
        import matplotlib
        matplotlib.use("Agg")
        for dpi in (100, 80, 60, 45, 30):
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
            uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
            if len(uri) <= max_bytes:
                return uri
        return uri

    # The app submits answers itself. Block scripts from POSTing to submit endpoints,
    # because quiz pages tell the reader to "POST your answer to .../submit" and models obey.
    import httpx as _httpx
    _orig_post = _httpx.post
    def _guarded_post(url, *a, **k):
        if "submit" in str(url).lower():
            raise RuntimeError("Do not submit. Only set ANSWER; the app submits it for you.")
        return _orig_post(url, *a, **k)
    _httpx.post = _guarded_post
    _orig_client_post = _httpx.Client.post
    def _guarded_client_post(self, url, *a, **k):
        if "submit" in str(url).lower():
            raise RuntimeError("Do not submit. Only set ANSWER; the app submits it for you.")
        return _orig_client_post(self, url, *a, **k)
    _httpx.Client.post = _guarded_client_post

    _LLM = os.environ.get("LLM_BASE_URL", "https://aipipe.org/openai/v1")
    _HDR = {"Authorization": "Bearer " + os.environ.get("AIPIPE_TOKEN", "")}

    def ask_llm(prompt, model="gpt-4.1-mini"):
        """Ask the LLM a question from inside the script (e.g. to interpret text). Returns text."""
        r = _orig_post(_LLM + "/chat/completions", headers=_HDR, timeout=60,
                       json={"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    def transcribe(path):
        """Speech to text for an audio file, through AI Pipe's OpenAI audio endpoint."""
        last = None
        for model in ("gpt-4o-mini-transcribe", "whisper-1"):
            with open(path, "rb") as f:
                r = _orig_post(_LLM + "/audio/transcriptions", headers=_HDR, timeout=120,
                               data={"model": model}, files={"file": (os.path.basename(path), f)})
            if r.status_code == 200:
                return r.json().get("text", "")
            last = f"{model}: HTTP {r.status_code} {r.text[:200]}"
        raise RuntimeError("Transcription failed: " + str(last))

    def absolute(url):
        from urllib.parse import urljoin
        return urljoin(PAGE["url"], url) if PAGE else url

    def render(url, timeout_ms=30000):
        """Open a page in a headless browser so its JavaScript runs; return url, text, html, links."""
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            browser = p.chromium.launch(args=["--no-sandbox"])
            try:
                page = browser.new_page()
                page.goto(absolute(url), wait_until="networkidle", timeout=timeout_ms)
                return {"url": page.url, "text": page.inner_text("body"), "html": page.content(),
                        "links": page.eval_on_selector_all("a[href]", "els => els.map(e => e.href)")}
            finally:
                browser.close()

    def download(url, name=None):
        """Download a file next to the script and return its local path."""
        import httpx
        url = absolute(url)
        name = name or (url.split("?")[0].rstrip("/").split("/")[-1] or "download.bin")
        r = httpx.get(url, follow_redirects=True, timeout=60)
        r.raise_for_status()
        with open(name, "wb") as f:
            f.write(r.content)
        return os.path.abspath(name)

    def plot_scatter(df, x, y, title=None):
        """Scatterplot with a dotted red regression line and labelled axes."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(df[x], df[y])
        m, b = np.polyfit(df[x], df[y], 1)
        xs = np.linspace(df[x].min(), df[x].max(), 50)
        ax.plot(xs, m * xs + b, "r:", linewidth=2)
        ax.set_xlabel(x); ax.set_ylabel(y)
        if title: ax.set_title(title)
        uri = png_data_uri(fig)
        plt.close(fig)
        return uri
''')

EPILOGUE = textwrap.dedent('''
    print("__ANSWER__" + json.dumps(ANSWER, default=str))
''')


async def run_python(code: str, files: dict, page: dict | None, timeout: float) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        script = os.path.join(tmp, "solve.py")
        with open(script, "w") as f:
            f.write(PRELUDE + "\n" + code + "\n" + EPILOGUE)
        env = {**os.environ, "P2_FILES": json.dumps(files), "MPLBACKEND": "Agg"}
        if page:
            page_path = os.path.join(tmp, "page.json")
            with open(page_path, "w") as f:
                json.dump(page, f)
            env["P2_PAGE"] = page_path
        proc = await asyncio.create_subprocess_exec(
            sys.executable, script, cwd=tmp, env=env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            proc.kill()
            return {"ok": False, "error": f"Timed out after {timeout:.0f}s"}
        out, err = out.decode(errors="replace"), err.decode(errors="replace")
        marker = out.rfind("__ANSWER__")
        if proc.returncode == 0 and marker >= 0:
            return {"ok": True, "answer": json.loads(out[marker + 10:].strip()), "stdout": out[:marker][-2000:]}
        return {"ok": False, "error": (err or out)[-3000:]}
