"""Validate compact Gemma sliding-window storage against the full Q8 KV cache."""
import ctypes as C
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import blackwell as b
from blackwell import c,lib,root
from qwen_eval import gpu

OUT=Path(".local/experiment/window01")


def prompt(target,pos):
    lines=[f"Project {i+1000} uses room {i%397+100}." for i in range(1800)]
    def make(n):
        entries=lines[:n]
        entries.insert(round(n*pos),"Project Meridian uses room 738.")
        return "\n".join(entries)+"\nWhich room does Project Meridian use? Reply with the number only."
    lo,hi=0,len(lines)
    while lo<hi:
        mid=(lo+hi+1)//2
        count=lib.encode(c.template(make(mid)).encode(),buf,b.capacity)
        if 0<count<=target:
            lo=mid
        else:
            hi=mid-1
    return make(lo)


def probe(size,compact):
    global buf
    b.capacity=size
    buf=(C.c_int*size)()
    lib.configure_window.argtypes=[C.c_int,C.c_bool]
    lib.configure_window.restype=C.c_bool
    if not lib.configure_window(size,compact):
        raise RuntimeError("cache configuration")
    c.adapter.mode="full"
    c.adapter.load_state_dict(torch.load(root.parent/"progress02/stage2.pt",weights_only=True))
    c.adapter.prior=torch.load(root/"prior.pt",weights_only=True)
    with torch.no_grad():
        for layer in c.adapter.reads:
            layer.query.mul_(.1)
    b.configure("gpu",.15)
    assert lib.active_window()==size
    logits=[]
    samples=[]
    for n,where in [(300,.2),(1150,.8),(2270,.4),(3820,.06)]:
        p=prompt(n,where)
        count=lib.encode(c.template(p).encode(),buf,size)
        assert n-24<=count<=n
        scores=lib.prefill(buf,count)
        if not scores:
            raise RuntimeError("prefill")
        logits.append(np.ctypeslib.as_array(scores,shape=(c.vocab,)).copy())
        samples.append((count,hashlib.sha256(p.encode()).hexdigest()))
    values=torch.from_numpy(np.stack(logits))
    assert torch.isfinite(values).all()
    path=OUT/"reference.pt"
    result=dict(capacity=size,compact=compact,samples=samples)
    if not compact:
        torch.save((values,samples),path)
    else:
        ref,keys=torch.load(path,weights_only=True)
        assert keys==samples
        cosine=torch.nn.functional.cosine_similarity(values,ref,dim=1)
        result.update(cosine=cosine.tolist(),argmax_matches=int((values.argmax(-1)==ref.argmax(-1)).sum()))
        print("agreement",result["cosine"],result["argmax_matches"])
        if cosine.min()<.99 or result["argmax_matches"]!=4:
            raise RuntimeError("cache regression")
    result["retrieval"]=[]
    for target,pos in [(size-500,.05),(size-500,.5),(size-500,.94)]:
        p=prompt(target,pos)
        m=b.generate(p,"gpu",.15,None)
        assert target-24<=m["prompt_tokens"]<=target
        ok=m.pop("text").strip().strip("*")=="738"
        result["retrieval"].append(dict(position=pos,correct=ok,**m))
        print(target,pos,ok,m["finish_reason"],m["tokens"])
    result["free_mib"]=gpu()
    (OUT/f"probe-{size}-{int(compact)}.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    if gpu()<13900:
        raise RuntimeError("GPU busy")
    c.vocab=lib.load_model(b".local/models/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf",b".local/runtime/llama-b13810")
    assert c.vocab==262144
    try:
        probe(int(sys.argv[1]),bool(int(sys.argv[2])))
    finally:
        lib.shutdown_model()
