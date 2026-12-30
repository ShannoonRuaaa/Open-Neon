"""Run Qwen4 on the exact archived challenge text, one request at a time."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import urllib.request

from qwen_fetch import OUT as MODELS, FILES, REV
from qwen_tasks import OUT

RT=Path(".local/runtime/llama-b13810")
PROMPTS="a9cb9aec6c9551db1555a283c1598ff9bea914aff963d007e0b573cd440ec0cb"


def gpu():
    return int(subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=memory.free",
                                        "--format=csv,noheader,nounits"],text=True))


def main(out=OUT,expected=PROMPTS,window=4096):
    raw=(out/"tasks.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected:
        raise ValueError("prompt file changed")
    rows=json.loads(raw)
    unlimited=all(row["limit"] is None for row in rows)
    context=window if unlimited else 4608
    files=[MODELS/f"Qwen4-35B-A3B-UD-IQ4_XS-{i:05d}-of-00002.gguf" for i in (1,2)]
    for path,(size,sha) in zip(files,FILES):
        if path.stat().st_size!=size:
            raise ValueError(path)
        with path.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=sha:
                raise ValueError(path)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    base=f"http://127.0.0.1:{port}"
    def call(route,body=None,timeout=1800):
        request=urllib.request.Request(base+route,data=json.dumps(body).encode() if body else None,
                                       headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(request,timeout=timeout) as r:
            return json.load(r)
    env=os.environ.copy()
    env["LD_LIBRARY_PATH"]=f"{RT.resolve()}:{Path.home()}/.local/cuda-13.5/lib:"+env.get("LD_LIBRARY_PATH","")
    args=[str(RT/"llama-server"),"-m",str(files[0]),"--host","127.0.0.1","--port",str(port),
          "-c",str(context),"-np","1","-b","256","-ub","128","-fa","on","-ctk","q8_0","-ctv","q8_0",
          "--fit","on","--fit-target","800","--cache-ram","0","--no-context-shift",
          "--reasoning","off","--chat-template-kwargs",'{"enable_thinking":false,"reasoning_effort":"off"}']
    if unlimited:
        args.extend(["--predict","-1"])
    free=gpu()
    if free<13900:
        raise RuntimeError("GPU busy")
    dest=out/"qwen.jsonl"
    partial=out/"qwen.partial"
    if dest.exists():
        raise FileExistsError(dest)
    done=list(map(json.loads,partial.read_text().splitlines())) if partial.exists() else []
    for i,r in enumerate(done):
        assert r["sha256"]==rows[i]["sha256"] and r["limit"]==rows[i]["limit"] and r["revision"]==REV
        if unlimited:
            assert r["context"]==context
    with (out/f"server-{os.getpid()}.log").open("x") as log:
        p=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,env=env)
        print("server",p.pid,"free",free,"resume",len(done))
        try:
            for _ in range(240):
                if p.poll() is not None:
                    raise RuntimeError(f"llama-server exited {p.returncode}")
                try:
                    if call("/health",timeout=2)["status"]=="ok":
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("server startup")
            def predict(prompt,limit):
                response=call("/v1/chat/completions",dict(messages=[dict(role="user",content=prompt)],
                    temperature=0,seed=740,stream=False,cache_prompt=False,
                    **({} if limit is None else {"max_tokens":limit}),
                    chat_template_kwargs=dict(enable_thinking=False,reasoning_effort="off")))
                choice=response["choices"][0]
                msg=choice["message"]
                if msg.get("reasoning_content") or msg.get("reasoning"):
                    raise RuntimeError("unexpected thinking")
                stats=response["timings"]
                n=response["usage"]["prompt_tokens"]
                if n+(limit or 1)>context or choice["finish_reason"] not in ("stop","length"):
                    raise ValueError((n,limit,choice["finish_reason"]))
                if limit is None and choice["finish_reason"]=="length" and n+response["usage"]["completion_tokens"]<context-1:
                    raise RuntimeError("premature generation limit")
                return dict(text=msg["content"] or "",finish_reason=choice["finish_reason"],
                            prompt_tokens=n,tokens=response["usage"]["completion_tokens"],
                            seconds=stats["predicted_ms"]/1000,decode_steps=stats["predicted_n"],
                            prefill=stats["prompt_ms"]/1000)
            check=predict("What is 37 multiplied by 14? Give the number only.",None if unlimited else 32)
            print("smoke",check["text"].strip()=="518",check["prompt_tokens"],check["tokens"])
            if not check["text"].strip():
                raise RuntimeError("empty smoke response")
            with partial.open("a") as f:
                for i,row in enumerate(rows[len(done):],len(done)+1):
                    result=predict(row["prompt"],row["limit"])
                    info={k:v for k,v in row.items() if k not in ("prompt","prompt_tokens")}
                    info.update(model="qwen",revision=REV,context=context,vram_delta_mib=free-gpu(),**result)
                    print(json.dumps(info),file=f,flush=True)
                    print(i,row["key"],info["prompt_tokens"],info["tokens"],info["vram_delta_mib"])
            if len(partial.read_text().splitlines())!=len(rows):
                raise ValueError("incomplete")
            partial.rename(dest)
        finally:
            if p.poll() is None:
                p.terminate()
                p.wait(timeout=60)


if __name__=="__main__":
    with (OUT/"eval.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
