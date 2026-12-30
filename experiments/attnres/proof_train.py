"""Offline multi-token proof training and matched live teacher-forced checks."""
import ctypes as C
import hashlib
import json
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F

from confirm_run import ROOT,GGUF,check
from answer_fit import head
from qwen_eval import RT
from paperlib_data import OUT,REV

DATA="ac69fb627649130fb35d885ccbef3c98833810e40d9ba7e2cff8ad7f1bcf3473"
BASE="a6bb63c021e2d12120f3804d1ee198402309834d752d36d7e082ba1a6358787c"
D=2816
SEED=740613


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    check(OUT/"proofs.jsonl",DATA)
    lib=C.CDLL(str(ROOT/"qwen_vocab.so"))
    assert lib.load_vocab(bytes(GGUF))==262144
    def ids(s):
        buf=(C.c_int*1024)()
        n=lib.encode(s.encode(),buf,1024)
        assert 0<n<=1024
        return buf[:n]
    rows=list(map(json.loads,(OUT/"proofs.jsonl").read_text().splitlines()))
    random.Random(SEED).shuffle(rows)
    groups={"train":[],"dev":[]}
    old=json.loads((ROOT/"frontier02/tasks.json").read_bytes())
    hashes={r["sha256"] for r in old}
    for row in rows:
        prefix=ids(row["prefix"])
        full=ids(row["prefix"]+row["proof"])
        n=len(prefix)
        if len(full)>129 or len(full)-n<4 or full[:n]!=prefix:
            continue
        assert hashlib.sha256(row["prefix"].encode()).hexdigest() not in hashes
        groups[row["split"]].append(dict(module=row["module"],fingerprint=row["fingerprint"],ids=full,n=n))
    print("eligible",{k:len(v) for k,v in groups.items()})
    groups["train"]=groups["train"][:512]
    groups["dev"]=groups["dev"][:128]
    assert len(groups["train"])==512 and len(groups["dev"])==128
    families=[{r["module"].split("/")[0].split(".")[0] for r in rows} for rows in groups.values()]
    assert not families[0]&families[1]
    raw=json.dumps(groups,sort_keys=True).encode()
    path=OUT/"tokens.json"
    if path.exists() and path.read_bytes()!=raw:
        raise ValueError("token manifest changed")
    path.write_bytes(raw)
    print("sha",digest(path),"targets",{k:sum(len(r["ids"])-r["n"] for r in v) for k,v in groups.items()})


def load_runtime():
    import compare as c
    c.lib=lib=C.CDLL(str(OUT/"proof.so"))
    lib.forward_ids.restype=c.fp
    lib.configure.restype=C.c_bool
    lib.shutdown_model.restype=None
    lib.proof_record.argtypes=[C.c_bool]
    lib.proof_record.restype=None
    lib.proof_read.restype=c.fp
    lib.proof_upload.argtypes=[C.c_void_p,C.c_void_p]
    lib.proof_upload.restype=C.c_bool
    import blackwell as b
    from scale_calibration import setup,load
    check(ROOT/"scale01/selected.pt",BASE)
    setup(.5)
    state=torch.load(ROOT/"scale01/selected.pt",weights_only=True)
    assert torch.equal(state["strengths"],c.adapter.site_strengths)
    load()
    b.configure("gpu",.075)
    assert lib.active_window()==16384
    return b


def forward(lib,row):
    seq=row["ids"]
    n=row["n"]
    count=len(seq)-1
    assert 0<n<=count<=128
    ptr=lib.forward_ids((C.c_int*count)(*seq[:-1]),count)
    if not ptr:
        raise RuntimeError("teacher decode failed")
    ptr2=lib.proof_read(count)
    if not ptr2:
        raise RuntimeError("missing final hidden states")
    # At position n-1 the target is token n. Never include a target
    # in its own causal input or apply a loss to declaration tokens.
    x=torch.from_numpy(np.ctypeslib.as_array(ptr2,shape=(count,D))[n-1:].copy())
    y=torch.tensor(seq[n:])
    logits=torch.from_numpy(np.ctypeslib.as_array(ptr,shape=(count,262144))[n-1:])
    return x,y,logits


def trace(groups):
    b=load_runtime()
    b.lib.proof_record(True)
    try:
        for name in ("dev","train"):
            X,Y=[],[]
            for i,row in enumerate(groups[name]):
                x,y,logits=forward(b.lib,row)
                assert len(x)==len(y) and x.isfinite().all()
                if not i:
                    torch.save(logits[:4].clone(),OUT/(name+"-ref.pt"))
                    short={**row,"ids":row["ids"][:row["n"]+1]}
                    sx,_,_=forward(b.lib,short)
                    similarity=F.cosine_similarity(x[:1],sx).item()
                    print(name,"causal check",similarity)
                    assert similarity>.99
                X.append(x)
                Y.append(y)
                if (i+1)%64==0:
                    print(name,i+1)
            torch.save((torch.cat(X),torch.cat(Y)),OUT/(name+"-states.pt"))
    finally:
        b.lib.shutdown_model()


def adjust(x,a,b):
    return x+(x@a.T)@b


def train():
    torch.set_num_threads(5)
    torch.manual_seed(SEED)
    out=OUT/"rank8.pt"
    if out.exists():
        raise FileExistsError(out)
    project=head()
    x,y=torch.load(OUT/"train-states.pt",weights_only=True)
    v,t=torch.load(OUT/"dev-states.pt",weights_only=True)
    for name,states in [("train",x),("dev",v)]:
        ref=torch.load(OUT/(name+"-ref.pt"),weights_only=True)
        predicted=project(states[:len(ref)])
        cos=F.cosine_similarity(ref,predicted)
        print(name,"logit cosine",cos.tolist())
        assert cos.min()>.995
    a=torch.nn.Parameter(torch.randn(8,D)/D**.5)
    b=torch.nn.Parameter(torch.zeros(8,D))
    opt=torch.optim.AdamW([a,b],lr=.00035,weight_decay=.01)
    def loss(h,labels):
        return F.cross_entropy(project(adjust(h,a,b)),labels)
    @torch.no_grad()
    def validate(seen):
        total=correct=0
        for i in range(0,len(v),64):
            scores=project(adjust(v[i:i+64],a,b))
            labels=t[i:i+64]
            total+=float(F.cross_entropy(scores,labels,reduction="sum"))
            correct+=int((scores.argmax(-1)==labels).sum())
        data=dict(seen=seen,ce=total/len(t),correct=correct,tokens=len(t))
        print(json.dumps(data))
        return data
    history=[validate(0)]
    for step,idx in enumerate(torch.randperm(len(x)).split(64),1):
        opt.zero_grad(set_to_none=True)
        ce=loss(x[idx],y[idx])
        ce.backward()
        torch.nn.utils.clip_grad_norm_([a,b],1.,error_if_nonfinite=True)
        opt.step()
        if step%50==0:
            print("batch",step,"of",(len(x)+63)//64)
    history.append(validate(len(x)))
    assert a.isfinite().all() and b.isfinite().all() and b.norm()>0
    torch.save(dict(down=a.detach(),up=b.detach(),parent=BASE,data=DATA,revision=REV,
                    tokens=digest(OUT/"tokens.json"),trained=len(y)),out)
    (OUT/"training.json").write_text(json.dumps(dict(history=history,sha256=digest(out)),indent=2)+"\n")


def upload(lib):
    state=torch.load(OUT/"rank8.pt",weights_only=True)
    assert state["parent"]==BASE and state["data"]==DATA
    a,b=state["down"].contiguous(),state["up"].contiguous()
    assert a.shape==b.shape==(8,D) and a.dtype==b.dtype==torch.float32
    assert lib.proof_upload(a.data_ptr(),b.data_ptr())
    return a,b


def evaluate(groups):
    b=load_runtime()
    lib=b.lib
    lib.proof_record(True)
    report={}
    try:
        for name in ("base","proof"):
            if name=="proof":
                down,up=upload(lib)
            total=n=correct=0
            for i,row in enumerate(groups["dev"]):
                x,y,logits=forward(lib,row)
                if i==0:
                    if name=="base":
                        ref=x
                    else:
                        expected=adjust(ref,down,up)
                        relative=float((expected-x).norm()/expected.norm())
                        assert relative<1e-5
                        report["relative_error"]=relative
                total+=float(F.cross_entropy(logits,y,reduction="sum"))
                correct+=int((logits.argmax(-1)==y).sum())
                n+=len(y)
            report[name]=dict(ce=total/n,correct=correct,tokens=n)
            print(name,report[name])
        (OUT/"live.json").write_text(json.dumps(report,indent=2)+"\n")
    finally:
        lib.shutdown_model()


if __name__=="__main__":
    phase=sys.argv[1]
    if phase!="prepare":
        check(OUT/"tokens.json","f13e851013550a871632ac184090cf7b6cb8f9074e2a3eaa395bffa6d5cde273")
    if phase=="prepare":
        prepare()
    elif phase=="train":
        train()
    elif phase in ("trace","evaluate"):
        groups=json.loads((OUT/"tokens.json").read_bytes())
        (trace if phase=="trace" else evaluate)(groups)
    else:
        raise ValueError(phase)
