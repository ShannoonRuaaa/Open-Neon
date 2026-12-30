"""Send a single text request to the local Gemma 4 server."""
import json
import sys
from urllib.request import Request, urlopen


def ask(prompt: str) -> str:
    payload = {
        "model": "gemma-4-26b-a4b-it",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = Request(
        "http://127.0.0.1:8094/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=180) as response:
        result = json.load(response)
    return result["choices"][0]["message"]["content"]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python3 examples/ask_gemma4.py 'Your question'")
    print(ask(" ".join(sys.argv[1:])))
