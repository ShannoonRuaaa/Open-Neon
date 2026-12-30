"""Locked 4K challenge with four verified references and Adaptive 15%."""
import ctypes as C
import hashlib
import json
import sys
import torch
import numpy as np
import blackwell as b
from blackwell import lib,c,root
import challenge as t
from higher_bench import models

work=root.parent
supervised="--supervised" in sys.argv
output=work/("answer15" if supervised else "adaptive15")/"challenge"
# Digests of the full G740 response archives, before any new training.
DIGESTS={
"gemma": ("b1ee840a51b20610b9d4cb83efec02a414a31985124474f1df3ddb650b8cb912","684f95ea3e3139249beb80fcc74c941fa6bb4194f92afb3de79cd71ce324ad30"),
"baseline": ("c4ef89a909a1a828fb809185f5ef6031b25958c4a740b9732ef3a6ff722ee326","679e0d890d554655ad63bdec10d63b40f3029bd419d87e1454c83849d2d06e92"),
"candidate": ("4d5f6051e8f35751902562c2b39741900c1b3f54febc5670f08df8a62f6549fd","ff17bf3585769674cf88e3264856442cdfd59d8ef52d441be88b1a28d0a58812"),
"trained25": ("4e5785c81d9db2e3b8e3194b25fbde9d1724abb4f30c4083998d77c1f49ed393","e59cb20c6a0416afbaae6a4c314db956c001b4a2d4342bff0e84322db578746b")}


def archived(label):
    if label=="adaptive":
        path=work/"adaptive15/challenge/adaptive.jsonl"
        if not path.exists():
            return []
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!="2e59b69df020a9bd4dfb739ccf0d5976c27d9659a7f648a39b6c42d26464a899":
            return []
        return list(map(json.loads,raw.splitlines()))
    result=[]
    for suffix,sha in zip((".jsonl",".extra.jsonl"),DIGESTS[label]):
        path=work/"higher"/(label+suffix)
        if not path.exists():
            return []
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=sha:
            return []
        result.extend(map(json.loads,raw.splitlines()))
    return result


def live_validation(label,rows):
    # Independent of the cached-branch loss. Recompute every block for each prompt.
    results=[]
    for kind,_,target,ids in rows:
        ptr=lib.prefill((C.c_int*len(ids))(*ids),len(ids))
        if not ptr:
            raise RuntimeError("validation prefill failed")
        scores=torch.from_numpy(np.ctypeslib.as_array(ptr,shape=(c.vocab,)))
        loss=float(-scores.log_softmax(0)[target])
        results.append(dict(kind=kind,correct=int(scores.argmax())==target,ce=loss))
    assert len(results)==192 and all(np.isfinite(r["ce"]) for r in results)
    (output/(label+".validation.json")).write_text(json.dumps(results)+"\n")
    print(json.dumps(dict(arm=label,live_correct=sum(r["correct"] for r in results),
                          live_ce=sum(r["ce"] for r in results)/len(results))))


def run():
    t.c,t.lib,t.buf=c,lib,(C.c_int*4096)()
    first=list(t.suite())
    second=list(t.suite(True))
    tasks=[first,second,list(t.paired_lengths())]
    for keys in ({"walk","5-ordering","6-elimination"},{"decode","9-game"}):
        tasks.append([(k,key,q,a,1024) for k,key,q,a,_ in first+second if k in ("code","explain") and key in keys])
    assert [len(s) for s in tasks]==[61,16,12,3,2]
    output.mkdir(exist_ok=True)
    probes={(1,"rolling"),(1,"14-distribution"),(1,"2400-join"),(2,"2-routes"),(3,"4000-ledger")}
    arms=models[:4]+[("adaptive",.15,None)]
    if supervised:
        arms.append(("supervised",.15,None))
        manifest=json.loads((output.parent/"manifest.json").read_bytes())
        training={tuple(row[3]) for row in manifest}
        for suite in tasks:
            for _,_,prompt,_,_ in suite:
                try:
                    ids=c.encode(c.template(prompt))
                except ValueError:
                    continue  # Longer than the 128-token training limit.
                if tuple(ids) in training:
                    raise ValueError("benchmark prompt found in training data")
    for label,s,path in arms:
        dest=output/(label+".jsonl")
        if dest.exists():
            if len(dest.read_text().splitlines())!=94:
                raise ValueError("incomplete output")
            continue
        mode="gpu" if s else "native"
        c.adapter.site_strengths=None
        c.adapter.mode="full"
        if s:
            if label in ("adaptive","supervised"):
                b.load_adaptive(label=="supervised")
            else:
                c.adapter.load_state_dict(torch.load(path,weights_only=True))
            c.adapter.prior=torch.load(root/"prior.pt",weights_only=True)
            with torch.no_grad():
                for layer in c.adapter.reads:
                    layer.query.mul_(.1)
        b.configure(mode,s)
        def generate(i,item):
            task,key,prompt,answer,limit=item
            return dict(model=label,task=task,key=key,answer=answer,run=i,
                        **b.generate(prompt,mode,s,limit))
        ref=archived(label) if label!=arms[-1][0] and "--fresh" not in sys.argv else []
        if ref:
            matches=[]
            for i,suite in enumerate(tasks,1):
                for item in suite:
                    if (i,item[1]) not in probes:
                        continue
                    expected=next(r for r in ref if r["run"]==i and r["key"]==item[1])
                    fresh=generate(i,item)
                    matches.append(all(expected[k]==fresh[k] for k in ("text","tokens","finish_reason","prompt_tokens","answer")))
            print(json.dumps(dict(arm=label,probes=matches)))
            if len(matches)!=5 or not all(matches):
                ref=[]
        tmp=dest.with_suffix(".partial")
        with tmp.open("w") as f:
            for i,suite in enumerate(tasks,1):
                rows=([r for r in ref if r["run"]==i] if ref else (generate(i,v) for v in suite))
                for row in rows:
                    print(json.dumps(row),file=f,flush=True)
                print(json.dumps(dict(arm=label,suite=i,reused=bool(ref))))
        if len(tmp.read_text().splitlines())!=94:
            raise RuntimeError("incomplete comparison")
        tmp.replace(dest)
        if supervised and label in ("adaptive","supervised"):
            live_validation(label,manifest[:192])


if __name__=="__main__":
    b.capacity=4096
    lib.enable_long_context()
    c.vocab=lib.load_model(b".local/models/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf",b".local/runtime/llama-b13810")
    if c.vocab!=262144:
        raise RuntimeError("model load failed")
    try:
        run()
    finally:
        lib.shutdown_model()
