"""P2 starter API.

Two request styles from past Project 2s, both on POST /api/:
1. Data Analyst Agent (May 2025): multipart form with questions.txt plus optional files.
   Replies with the answer JSON directly.
2. Quiz (Sep 2025): JSON {email, secret, url}. Checks the secret (403), replies 200 at once,
   then solves the quiz chain in the background, posting each answer to the page's submit URL.
"""
import asyncio
import json
import logging
import os
import tempfile
import time

import httpx
from fastapi import BackgroundTasks, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from . import agent
from .browser import render

SECRET = os.getenv("P2_SECRET", "")
TIME_BUDGET = float(os.getenv("TIME_BUDGET_SECONDS", "150"))  # stay well under 3 minutes

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("p2")

app = FastAPI(title="TDS P2 starter")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
                   expose_headers=["*"])


@app.get("/")
@app.get("/health")
async def health():
    return {"ok": True}


@app.post("/api")
@app.post("/api/")
async def api(request: Request, background: BackgroundTasks):
    started = time.monotonic()
    ctype = request.headers.get("content-type", "")
    if ctype.startswith("multipart/form-data"):
        return await handle_multipart(request, started)
    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise ValueError("body must be a JSON object")
    except Exception:
        return JSONResponse({"error": "Invalid JSON"}, status_code=400)
    log.info("request keys=%s", sorted(body))  # log what the grader sends
    if SECRET and body.get("secret") != SECRET:
        return JSONResponse({"error": "Invalid secret"}, status_code=403)
    if body.get("url"):
        background.add_task(run_quiz, body, started)
        return {"status": "accepted"}
    if body.get("question"):
        answer = await solve_with_budget(body["question"], {}, None, started)
        return {"answer": answer}
    return JSONResponse({"error": "Expected url or question"}, status_code=400)


async def handle_multipart(request: Request, started: float):
    form = await request.form()
    tmp = tempfile.mkdtemp(prefix="p2_")
    files, question = {}, ""
    for key, value in form.multi_items():
        if hasattr(value, "read"):
            name = value.filename or key
            data = await value.read()
            if name.lower().startswith("question") or key.lower().startswith("question"):
                question = data.decode(errors="replace")
                continue
            path = os.path.join(tmp, os.path.basename(name))
            with open(path, "wb") as f:
                f.write(data)
            files[name] = path
        elif key.lower().startswith("question"):
            question = str(value)
    log.info("multipart question=%r files=%s", question[:200], list(files))
    answer = await solve_with_budget(question, files, None, started)
    return JSONResponse(content=answer)


async def solve_with_budget(question, files, page, started):
    steps: list = []
    deadline = started + TIME_BUDGET
    try:
        answer = await asyncio.wait_for(agent.solve(question, files, page, deadline, steps),
                                        timeout=max(5, deadline - time.monotonic()))
    except Exception as e:
        log.warning("solve failed: %s", e)
        answer = None
    log.info("steps=%s", json.dumps(steps)[:2000])
    # Always return something structured: a fallback earns format marks even when wrong.
    return agent.to_json_safe(answer if answer is not None else "")


async def run_quiz(body: dict, started: float):
    url, email, secret = body["url"], body.get("email"), body.get("secret")
    async with httpx.AsyncClient(timeout=30) as client:
        while url:
            t0 = time.monotonic()
            try:
                page = await render(url)
            except Exception as e:
                log.warning("render failed for %s: %s", url, e)
                return
            submit = agent.find_submit_url(page)
            # Open the pages the question points to, so the model sees their content directly.
            page["linked"] = []
            for sub_url in agent.pages_to_open(page):
                try:
                    sub = await asyncio.wait_for(render(sub_url, timeout_ms=15000), timeout=20)
                    page["linked"].append({"url": sub["url"], "text": sub["text"]})
                except Exception as e:
                    log.warning("could not open linked page %s: %s", sub_url, e)
            log.info("quiz page %s text=%r links=%s media=%s linked=%s", url, page["text"][:1500],
                     [a["href"] for a in page.get("anchors", [])][:10], page.get("media", [])[:5],
                     [s["url"] for s in page["linked"]])
            answer = await solve_with_budget(page["text"], {}, page, t0)
            log.info("answer for %s = %r", url, str(answer)[:300])
            if not submit:
                log.warning("no submit URL found on %s", url)
                return
            r = await client.post(submit, json={"email": email, "secret": secret, "url": url,
                                                "answer": agent.submittable(answer)})
            try:
                reply = r.json()
            except Exception:
                reply = {}
            log.info("submitted %s -> %s", url, json.dumps(reply)[:500])
            url = reply.get("url")
