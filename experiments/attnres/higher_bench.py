"""Benchmark higher blends against the frozen challenge. Keep raw outputs local."""
import ctypes as C
import hashlib
import json
import sys
import torch
import blackwell as b
import challenge as tasks
from blackwell import c, lib, root

work = root.parent
out = work/"higher"
hashes = [
    "ad0c550837a01ecedccfa366d3e36b6758e2008470c06f4ff7c2c9982c14a32e",
    "f7eaceaa6bb44539a769f5f8d60bd7d20629c93dee4f088dcabcd05868ebc2e5",
    "cccac803835849d030120cac91fef521911289f6cc5f3d391b61145daef3b4f7",
    "12b7c4372760b778ff7dc542ee27ab9e7362a58945e502119f27c6d6f9a0eb99",
]
models = [
    ("gemma",0,None),
    ("baseline",.05,root/"stage3.pt"),
    ("candidate",.15,work/"progress02/stage2.pt"),
    ("trained25",.25,work/"progress03/stage1.pt"),
    ("trained30",.30,work/"progress03/stage2.pt"),
    ("trained40",.40,work/"progress03/stage3.pt"),
]


def frozen_runs():
    for i,digest in enumerate(hashes,1):
        data=(work/f"challenge{i:02d}.jsonl").read_bytes()
        if hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError("baseline outputs changed")
        yield list(map(json.loads,data.splitlines()))


def run(extended=False):
    tasks.c,tasks.lib,tasks.buf=c,lib,(C.c_int*4096)()
    previous=[] if "--fresh" in sys.argv or extended else list(frozen_runs())
    retry={"5-ordering","6-elimination","walk"}
    suites=[list(tasks.suite()),list(tasks.suite(True)),list(tasks.paired_lengths())]
    suites.append([(t,k,q,a,1024) for t,k,q,a,_ in suites[1] if k in retry])
    if extended:
        # Keep original retry scores separate. Apply the same 1024 budget
        # to all six arms for any additional capped coding/explanation tasks.
        capped=set()
        for label,_,_ in models:
            for row in map(json.loads,(out/(label+".jsonl")).read_text().splitlines()):
                if row["task"] in ("code","explain") and row["finish_reason"]=="length" and row["key"] not in retry:
                    capped.add(row["key"])
        more=[(t,k,q,a,1024) for group in suites[:2] for t,k,q,a,_ in group
              if t in ("code","explain") and k in capped]
        if not more:
            return
    probes={(1,"rolling"),(1,"14-distribution"),(1,"2400-join"),
            (2,"2-routes"),(3,"4000-ledger")}
    out.mkdir(exist_ok=True)
    for label,strength,path in models:
        dest=out/(label+(".extra.jsonl" if extended else ".jsonl"))
        expected=len(more) if extended else 92
        if dest.exists():
            if len(dest.read_text().splitlines())!=expected:
                raise RuntimeError("incomplete output")
            continue
        if path:
            c.adapter.load_state_dict(torch.load(path,weights_only=True))
            c.adapter.prior=torch.load(root/"prior.pt",weights_only=True)
            with torch.no_grad():
                for layer in c.adapter.reads:
                    layer.query.mul_(.1)
        mode="gpu" if path else "native"
        b.configure(mode,strength)
        def generate(item,run_id):
            task,key,prompt,answer,limit=item
            result=b.generate(prompt,mode,strength,limit)
            return dict(model=label,task=task,key=key,answer=answer,run=run_id,**result)
        use_previous=False
        if strength<=.15 and previous:
            matches=[]
            for run_id,suite in enumerate(suites,1):
                for item in suite:
                    if (run_id,item[1]) not in probes:
                        continue
                    orig=next(r for r in previous[run_id-1] if r["model"]==label and r["key"]==item[1])
                    fresh=generate(item,run_id)
                    matches.append(all(orig[k]==fresh[k] for k in ("text","tokens","prompt_tokens","finish_reason","answer")))
            use_previous=all(matches) and len(matches)==len(probes)
            print(json.dumps(dict(label=label,matched=matches,reuse=use_previous)),flush=True)
        tmp=dest.with_suffix(".partial")
        with tmp.open("w") as stream:
            for i,suite in ([(5,more)] if extended else enumerate(suites,1)):
                if use_previous:
                    rows=(dict(r,run=i) for r in previous[i-1] if r["model"]==label)
                else:
                    rows=(generate(item,i) for item in suite)
                for r in rows:
                    print(json.dumps(r),file=stream,flush=True)
                print(json.dumps(dict(label=label,suite=i)),flush=True)
        if len(tmp.read_text().splitlines())!=expected:
            raise RuntimeError("incomplete arm")
        tmp.replace(dest)


if __name__=="__main__":
    b.capacity=4096
    lib.enable_long_context()
    c.vocab=lib.load_model(b".local/models/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf",b".local/runtime/llama-b13810")
    if c.vocab!=262144:
        raise RuntimeError("unexpected model")
    try:
        run("--extended" in sys.argv)
    finally:
        lib.shutdown_model()
