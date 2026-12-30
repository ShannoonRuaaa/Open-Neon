"""Calibrate residual weights on the previous 192 development examples only."""
import ctypes as C
import hashlib
import json

import numpy as np
import torch
import blackwell as b
from blackwell import c,lib
from confirm_run import check,ROOT,GGUF,WEIGHTS
from qwen_eval import gpu,RT

OUT=ROOT/"scale01"
SOURCE=ROOT/"answer15/supervised.pt"


def setup(scale):
    c.adapter.mode="full"
    b.load_adaptive(True)
    c.adapter.site_strengths.mul_(scale)
    c.adapter.prior=torch.load(ROOT/"progress01/prior.pt",weights_only=True)
    with torch.no_grad():
        for layer in c.adapter.reads:
            layer.query.mul_(.1)


def load():
    if gpu()<13900:
        raise RuntimeError("GPU busy")
    b.capacity=16384
    lib.configure_window.argtypes=[C.c_int,C.c_bool]
    lib.configure_window.restype=C.c_bool
    if not lib.configure_window(b.capacity,True):
        raise RuntimeError("compact window failed")
    c.vocab=lib.load_model(bytes(GGUF),bytes(RT))
    assert c.vocab==262144


def run():
    OUT.mkdir(exist_ok=True)
    if (OUT/"selected.pt").exists():
        raise FileExistsError("calibration already finished")
    check(SOURCE,WEIGHTS[SOURCE])
    manifest=ROOT/"answer15/manifest.json"
    check(manifest,"a9bc9feadde49af32f77ca50155cdc6cb6aa0a092e6ee403fcfa0ccacb0e7654")
    rows=json.loads(manifest.read_bytes())[:192]
    load()
    history=[]
    try:
        for scale in [0,.25,.5,.75,1.0]:
            if scale:
                setup(scale)
            b.configure("gpu" if scale else "native",scale*.15)
            assert lib.active_window()==b.capacity
            correct=0
            loss=0.
            for _,_,target,ids in rows:
                ptr=lib.prefill((C.c_int*len(ids))(*ids),len(ids))
                if not ptr:
                    raise RuntimeError("prefill failed")
                scores=torch.from_numpy(np.ctypeslib.as_array(ptr,shape=(c.vocab,)))
                loss-=float(scores.log_softmax(0)[target])
                correct+=int(scores.argmax()==target)
            assert np.isfinite(loss)
            result=dict(scale=scale,correct=correct,ce=loss/len(rows))
            history.append(result)
            print(json.dumps(result))
    finally:
        lib.shutdown_model()
    # Native is a control only. Break ties using the full vocabulary loss.
    best=min(history[1:],key=lambda x:(-x["correct"],x["ce"]))
    state=torch.load(SOURCE,weights_only=True)
    state["strengths"]=state["strengths"]*best["scale"]
    state["scale"]=best["scale"]
    state["objective"]="calibrated_answer_ce"
    path=OUT/"selected.pt"
    torch.save(state,path)
    audit=dict(validation=history,selected=best,mean=float(state["strengths"].mean()),
               sha256=hashlib.sha256(path.read_bytes()).hexdigest(),parent=WEIGHTS[SOURCE])
    (OUT/"scale.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit))


if __name__=="__main__":
    run()
