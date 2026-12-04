"""One request to an OpenAI-compatible chat-completions endpoint, retried on transport and server errors."""

import json
import time
import urllib.error
import urllib.request

ATTEMPTS = 5


def post_chat_completion(base_url: str, api_key: str, body: dict) -> dict:
    """The endpoint's JSON response to `body`; raises RuntimeError once every attempt has failed."""
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    error = None
    for attempt in range(ATTEMPTS):
        request = urllib.request.Request(url, json.dumps(body).encode(), headers)
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                return json.load(response)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            error = exc
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"chat completion failed after {ATTEMPTS} attempts for model {body.get('model')}: {error}")
