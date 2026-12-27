"""Minimal client for any OpenAI-compatible API (standard library only)."""
import json
import time
import urllib.error
import urllib.request

from .config import Settings


def post(settings: Settings, path: str, payload: dict, retries: int = 3) -> dict:
    request = urllib.request.Request(
        settings.base_url.rstrip("/") + path,
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {settings.api_key}", "Content-Type": "application/json"},
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503) or attempt == retries - 1:
                raise
        except urllib.error.URLError:
            if attempt == retries - 1:
                raise
        time.sleep(2**attempt)
    raise RuntimeError("unreachable")


def chat(settings: Settings, system: str, user: str) -> tuple[str, dict]:
    data = post(settings, "/chat/completions", {
        "model": settings.llm_model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    })
    return data["choices"][0]["message"]["content"], data.get("usage", {})
