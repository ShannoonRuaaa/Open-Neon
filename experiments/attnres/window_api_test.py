"""Smoke test automatic and explicit generation lengths on loopback."""
import json
from pathlib import Path
import socket
import subprocess
import time
import urllib.request


def main():
    with socket.socket() as s:
        s.bind(("127.0.0.1",8095))
    def call(path,body=None):
        req=urllib.request.Request("http://127.0.0.1:8095/"+path,
              data=None if body is None else json.dumps(body).encode(),
              headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=300) as f:
            return json.load(f)
    log=Path(".local/experiment/window01/api.log")
    log.parent.mkdir(exist_ok=True)
    with log.open("w") as f:
        p=subprocess.Popen(["bash","experiments/attnres/chat.sh","--serve"],stdout=f,stderr=f)
        try:
            for _ in range(90):
                if p.poll() is not None:
                    raise RuntimeError("server exited")
                try:
                    status=call("health")
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise RuntimeError("startup timeout")
            assert status["context"]==16384
            body={"messages":[{"role":"user","content":"List every integer from 1 through 130 in order, separated by commas. Do not skip or abbreviate. Output only the list."}]}
            for option in [None,"max_tokens","max_completion_tokens"]:
                response=call("v1/chat/completions",body if not option else {**body,option:5})
                n=response["usage"]["completion_tokens"]
                stop=response["choices"][0]["finish_reason"]
                print(option,n,stop)
                if option:
                    assert n==5 and stop=="length"
                else:
                    assert n>256 and stop=="stop"
        finally:
            if p.poll() is None:
                p.terminate()
                p.wait(timeout=30)


if __name__=="__main__":
    main()
