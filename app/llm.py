"""LLM access through AI Pipe (OpenAI-compatible), with a fallback model and a mock mode."""
import json
import logging
import os

import httpx

BASE_URL = os.getenv("LLM_BASE_URL", "https://aipipe.org/openai/v1")
TOKEN = os.getenv("AIPIPE_TOKEN", "")
MODELS = [m.strip() for m in os.getenv("LLM_MODELS", "gpt-4.1-mini,gpt-4.1-nano").split(",") if m.strip()]
MOCK = os.getenv("MOCK_LLM") == "1"


async def chat(messages: list[dict], timeout: float = 60.0) -> str:
    """Return the assistant text. Tries each model in LLM_MODELS until one answers."""
    if MOCK:
        return _mock(messages)
    last_error = None
    async with httpx.AsyncClient(timeout=timeout) as client:
        for model in MODELS:
            try:
                r = await client.post(
                    f"{BASE_URL}/chat/completions",
                    headers={"Authorization": f"Bearer {TOKEN}"},
                    json={"model": model, "messages": messages, "temperature": 0},
                )
                if r.status_code != 200:
                    # Keep the provider's own explanation; a bare status code hides the cause.
                    raise RuntimeError(f"{model}: HTTP {r.status_code}: {r.text[:300]}")
                return r.json()["choices"][0]["message"]["content"]
            except Exception as e:  # try the next model
                last_error = e
                logging.getLogger("p2").warning("LLM call failed: %s", e)
    raise RuntimeError(f"All LLM models failed: {last_error}")


async def transcribe(data: bytes, filename: str) -> str:
    """Speech to text through AI Pipe's OpenAI audio endpoint."""
    if MOCK:
        return "mock transcript: add up the numbers"
    last = None
    async with httpx.AsyncClient(timeout=120) as client:
        for model in ("gpt-4o-mini-transcribe", "whisper-1"):
            r = await client.post(f"{BASE_URL}/audio/transcriptions",
                                  headers={"Authorization": f"Bearer {TOKEN}"},
                                  data={"model": model}, files={"file": (filename, data)})
            if r.status_code == 200:
                return r.json().get("text", "")
            last = f"{model}: HTTP {r.status_code}: {r.text[:300]}"
            logging.getLogger("p2").warning("transcription failed: %s", last)
    raise RuntimeError(f"Transcription failed: {last}")


def _mock(messages: list[dict]) -> str:
    """Offline stand-in: writes code that answers the demo question in tests/sample."""
    text = json.dumps(messages)
    if "data.csv" in text:
        code = (
            "import pandas as pd\n"
            "df = pd.read_csv(FILES['data.csv'])\n"
            "top = df.sort_values('value', ascending=False).iloc[0]\n"
            "ANSWER = [int(len(df)), str(top['name']), float(round(df['value'].mean(), 3)), plot_scatter(df, 'id', 'value')]\n"
        )
    else:
        code = "import re\nnums = re.findall(r'Q(\\d+)', PAGE['text'] if PAGE else '')\nANSWER = f'mock answer {nums[0] if nums else 0}'\n"
    return f"```python\n{code}```"
