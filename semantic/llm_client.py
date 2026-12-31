# semantic/llm_client.py
# Direct HTTP client with multi-model fallback.
import os
import json
import re
import time
import urllib.request
import urllib.error

MODELS = [
    {
        "base_url": os.getenv("LLM_BASE_URL", ""),
        "model": os.getenv("LLM_MODEL", "default-model"),
        "api_key": os.getenv("LLM_API_KEY", ""),
    },
    {
        "base_url": os.getenv("LLM_BASE_URL", ""),
        "model": os.getenv("LLM_MODEL_FALLBACK", "default-model-fallback"),
        "api_key": os.getenv("LLM_API_KEY", ""),
    },
]

QUOTA_CODES = {402, 403, 429}
MAX_RETRIES = 5
BASE_BACKOFF = 2.0
TIMEOUT = 300
_active = 0


def _request_once(payload, cfg):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        cfg["base_url"], data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + cfg["api_key"],
        },
        method="POST")
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _normalize(content):
    if not content:
        return ""
    content = content.strip()
    if "<think>" in content and "</think>" in content:
        content = content.split("</think>", 1)[1].strip()
    return content


def chat(prompt, temperature=0.0, max_tokens=256):
    global _active
    base_url = os.getenv("LLM_BASE_URL", "")
    api_key = os.getenv("LLM_API_KEY", "")
    if not base_url or not api_key:
        raise RuntimeError(
            "Set LLM_BASE_URL and LLM_API_KEY environment variables to use "
            "LLM-based semantic decomposition.")
    for cfg in MODELS:
        cfg["base_url"] = base_url
        cfg["api_key"] = api_key
    n = len(MODELS)
    for shift in range(n):
        idx = (_active + shift) % n
        cfg = MODELS[idx]
        payload = {
            "model": cfg["model"],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": str(prompt)}]}
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        for attempt in range(MAX_RETRIES):
            try:
                result = _request_once(payload, cfg)
                content = result["choices"][0]["message"]["content"]
                _active = idx
                return _normalize(content)
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="ignore")
                print("LLM HTTP %s on %s: %s" % (e.code, cfg["model"], body[:200]))
                if e.code in QUOTA_CODES:
                    break
                if attempt < MAX_RETRIES - 1:
                    wait = BASE_BACKOFF * (2 ** attempt)
                    print("  retrying in %ss..." % wait)
                    time.sleep(wait)
            except Exception as e:
                print("LLM request failed on %s: %s" % (cfg["model"], e))
                if attempt < MAX_RETRIES - 1:
                    wait = BASE_BACKOFF * (2 ** attempt)
                    time.sleep(wait)
        print("  switching to next model...")
    raise RuntimeError("All LLM models exhausted")


chat_completion = chat
