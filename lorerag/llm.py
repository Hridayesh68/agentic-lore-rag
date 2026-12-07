"""Minimal local Ollama client (stdlib only, no API keys, streaming progress)."""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request

DEFAULT_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "stheno-8k:latest"


class OllamaError(RuntimeError):
    pass


def _post(url: str, payload: dict, timeout: int):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.URLError as exc:
        raise OllamaError(f"Cannot reach Ollama at {url} ({exc}). Is `ollama serve` running?") from exc


def list_models(base_url: str = DEFAULT_URL) -> list[str]:
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=5) as resp:
            return [m["name"] for m in json.loads(resp.read()).get("models", [])]
    except (urllib.error.URLError, OSError) as exc:
        raise OllamaError(f"Cannot reach Ollama at {base_url} ({exc}).") from exc


def generate(
    prompt: str,
    *,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_URL,
    num_ctx: int = 8192,
    num_predict: int = 2600,
    temperature: float = 0.75,
    stream: bool = True,
    timeout: int = 900,
) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": stream,
        "options": {"num_ctx": num_ctx, "num_predict": num_predict, "temperature": temperature},
    }
    with _post(f"{base_url}/api/generate", payload, timeout) as resp:
        if not stream:
            return (json.loads(resp.read()).get("response") or "").strip()
        out: list[str] = []
        words = 0
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("error"):
                raise OllamaError(obj["error"])
            token = obj.get("response", "")
            if token:
                out.append(token)
                words += token.count(" ") + token.count("\n")
                if sys.stdout.isatty():
                    print(f"\r  ...generating (~{words} words)", end="", flush=True)
            if obj.get("done"):
                break
        if sys.stdout.isatty():
            print("\r" + " " * 45 + "\r", end="", flush=True)
        return "".join(out).strip()
