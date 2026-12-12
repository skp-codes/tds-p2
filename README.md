---
title: TDS P2
emoji: 📊
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# TDS P2 starter

A data-question API that covers the request styles used in past TDS Project 2s:

| Style | Request to `POST /api/` | Reply |
| --- | --- | --- |
| Data Analyst Agent (May 2025) | multipart form: `questions.txt` + optional files | the answer JSON itself |
| LLM Analysis Quiz (Sep 2025) | JSON `{email, secret, url}` | `200 {"status":"accepted"}`, then solves the quiz chain in the background and POSTs each answer to the submit URL found on the page |
| TDS Solver (Jan 2025) | JSON `{secret, question}` | `{"answer": ...}` |

How it solves: the LLM writes a Python script, the app runs it in a subprocess, and errors go back to the
LLM until it works or the time budget (150 s by default) runs out. It always returns something
structured. Bad JSON gets 400 and a wrong secret gets 403.

## Files

- `app/main.py`: the API, the time budget and the quiz loop
- `app/agent.py`: prompt, retry loop, submit-URL finder
- `app/sandbox.py`: runs the generated script; gives it `FILES`, `PAGE`, `png_data_uri()`, `plot_scatter()`
- `app/browser.py`: Playwright rendering for JavaScript pages
- `app/llm.py`: AI Pipe client with fallback models; `MOCK_LLM=1` runs without a token

## Settings (environment variables)

| Name | Meaning |
| --- | --- |
| `AIPIPE_TOKEN` | your token from aipipe.org |
| `P2_SECRET` | the secret you'll submit in the P2 form |
| `LLM_MODELS` | models to try in order (default `gpt-4.1-mini,gpt-4.1-nano`) |
| `LLM_BASE_URL` | default `https://aipipe.org/openai/v1` |
| `TIME_BUDGET_SECONDS` | default `150` |

## Run locally (WSL / Linux / macOS)

```bash
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt
playwright install --with-deps chromium
cp .env.example .env   # then edit it
uv run --env-file .env uvicorn app.main:app --port 8000
```

Test from a second terminal:

```bash
curl -X POST http://127.0.0.1:8000/api/ -F "questions.txt=@tests/sample/questions.txt" -F "data.csv=@tests/sample/data.csv"
# expected: [20, "item18", 49.579, "data:image/png;base64,..."]
curl -s -o /dev/null -w "%{http_code}\n" -X POST http://127.0.0.1:8000/api/ -H "Content-Type: application/json" -d '{bad'      # 400
curl -s -o /dev/null -w "%{http_code}\n" -X POST http://127.0.0.1:8000/api/ -H "Content-Type: application/json" -d '{"secret":"wrong","url":"x"}'  # 403
```

## Deploy to Hugging Face Spaces (free, stays up without your laptop)

1. Create a Space: SDK **Docker**, template **Blank**, hardware **CPU basic (free)**, visibility Public.
2. In the Space's **Settings → Variables and secrets**, add secrets `AIPIPE_TOKEN` and `P2_SECRET`.
3. Push this folder to the Space's git repo. Hugging Face builds the Dockerfile.
4. Your endpoint is `https://<username>-<space-name>.hf.space/api/`.

Free Spaces sleep after about 48 hours without traffic. Open the URL the day before any evaluation.

## Telegram agent (works while you sleep)

`app/worker.py` logs in as you (a Telethon userbot) and, for tasks from @tdsiitmbot and your
P2 group, works out an answer with the P2 solver, replies, watches for the bot's verdict and
retries. It starts automatically with the web app (`@app.on_event("startup")`), so on an
always-on Hugging Face Space it keeps running after you close your laptop. Every action is
copied to your Telegram Saved Messages.

Set these as **Space secrets** (never commit them): `TG_API_ID`, `TG_API_HASH`, `TG_SESSION`,
`TG_P2_GROUP` (and optionally `TG_BOT`, default `tdsiitmbot`). Get the id/hash from
my.telegram.org, and make `TG_SESSION` by running `python gen_session.py` on your own machine.

It deliberately does NOT auto-answer tasks that need you — splitting marks, confirming your
identity, signing in, anything about money or personal info — it pings your Saved Messages
instead. Test it any time with `/test_agent` to the bot.
