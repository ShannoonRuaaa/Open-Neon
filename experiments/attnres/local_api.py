"""Single-user, loopback-only greedy chat for the SM120 adapter."""
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer


def template(messages):
    if not isinstance(messages,list) or not messages:
        raise ValueError("expected a list of messages")
    parts = []
    roles = {"system":"system", "user":"user", "assistant":"model"}
    for item in messages:
        role = roles[item["role"]]
        text = item["content"]
        if not isinstance(text,str) or "\0" in text:
            raise ValueError("only text messages supported")
        parts.append(f"<|turn>{role}\n{text}<turn|>\n")
    return "".join(parts) + "<|turn>model\n<|channel>thought\n<channel|>"


def serve(generate, capacity):
    model = "open-neon-gemma4"
    class Handler(BaseHTTPRequestHandler):
        def reply(self, obj, code=200):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self.reply(dict(status="ok",context=capacity))
            elif self.path == "/v1/models":
                self.reply(dict(object="list",data=[dict(id=model,object="model")]))
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self.send_error(404)
            if self.headers.get("Origin") or self.headers.get_content_type() != "application/json":
                return self.send_error(403)
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 131072:
                    raise ValueError("invalid request size")
                req = json.loads(self.rfile.read(size))
                if not isinstance(req,dict) or req.get("stream") or req.get("temperature",0) != 0:
                    raise ValueError("use nonstreaming greedy decoding")
                requested = req.get("max_completion_tokens",req.get("max_tokens"))
                limit = None if requested is None else int(requested)
                if limit is not None and not 1 <= limit <= capacity:
                    raise ValueError("invalid max_tokens")
                out = generate(template(req["messages"]),limit)
            except (TypeError, KeyError, ValueError) as e:
                return self.reply(dict(error=str(e)),400)
            self.reply(dict(id=f"chatcmpl-{time.time_ns()}", created=int(time.time()),
                            object="chat.completion", model=model,
                            choices=[dict(index=0,finish_reason=out["finish_reason"],
                                          message=dict(role="assistant",content=out["text"]))],
                            usage=dict(prompt_tokens=out["prompt_tokens"],completion_tokens=out["tokens"],
                                       total_tokens=out["tokens"]+out["prompt_tokens"])))
    with HTTPServer(("127.0.0.1",8095), Handler) as server:
        print("Open-Neon listening on http://127.0.0.1:8095", flush=True)
        server.serve_forever()
