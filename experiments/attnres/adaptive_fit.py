"""One-pass Adaptive 15% distillation using frozen native branches."""
from pathlib import Path
import json
import time
import hashlib
from collections import Counter

import torch

ROOT=Path(".local/experiment")
OUT=ROOT/"adaptive15"
DIGEST="151f15b5e7dbf7c4cc975a283f6cdb551321d95e0c89bf1d425c740c2c6bc31b"


def load(path):
    return torch.load(path,map_location="cpu",weights_only=True)


def shard(start):
    path=OUT/f"batch{start:05d}.pt"
    deadline=time.monotonic()+180
    while not path.exists():
        if time.monotonic()>deadline:
            raise RuntimeError(f"teacher stalled at {path}")
        time.sleep(.5)
    x=load(path)
    if x.shape!=(61,32,2816) or not x.isfinite().all():
        raise RuntimeError("bad shard")
    return x.transpose(0,1).float().contiguous()


def strengths(theta):
    # Each lies strictly between .01 and .29 with arithmetic mean .15.
    shifts=theta.tanh()
    return .15+.07*(shifts-shifts.mean())


def loss(x,q,g,prior,verify=False):
    # Simultaneous causal depth reads, matching the deployment temperature.
    keys=x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)
    native=prior[1:]
    scores=(keys@(q*.1).T).transpose(1,2)+native.log()
    weights=scores.softmax(-1)*native.sum(-1,keepdim=True)
    truth=native@x
    # e_i=(1-g_i)*scale_i*e_(i-1)+g_i*(read_i-truth_i).
    # Compose the lower triangular propagation matrix in log space.
    scale=prior.diag()[1:]
    acc=((1-g)*scale).log().cumsum(0)
    prop=(acc[:,None]-acc[None,:]).tril().exp().tril()*g[None,:]
    error=(prop@(weights-native))@x
    if verify:
        stream=x[:,0]
        for i in range(60):
            val=x[:,:i+2]
            norm=val*torch.rsqrt(val.square().mean(-1,keepdim=True)+1e-6)
            logits=(norm@(q[i]*.1))+native[i,:i+2].log()
            att=(logits.softmax(-1).unsqueeze(1)@val).squeeze(1)*native[i].sum()
            stream=((stream+x[:,i+1])*scale[i]).lerp(att,g[i])
            torch.testing.assert_close(error[:,i]+truth[:,i],stream,atol=1e-4,rtol=1e-4)
    return (error.square().sum(-1)/truth.square().sum(-1).clamp_min(1e-10)).mean()


def fit():
    torch.set_num_threads(2)
    torch.manual_seed(150740)
    manifest=(OUT/"manifest.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest()!=DIGEST:
        raise ValueError("unexpected training manifest")
    records=json.loads(manifest)
    if len({r[2] for r in records})!=20128 or len(records)!=20128:
        raise ValueError("duplicate data")
    base=load(ROOT/"progress02/stage2.pt")
    prior=load(ROOT/"progress01/prior.pt")
    if any((v!=1).any() for k,v in base.items() if k.endswith("weight")):
        raise RuntimeError("expected unit key norm")
    q=torch.nn.Parameter(torch.stack([base[f"reads.{i}.query"] for i in range(1,61)]))
    theta=torch.nn.Parameter(torch.zeros(60))
    opt=torch.optim.Adam([dict(params=[q],lr=.00004),dict(params=[theta],lr=.012)])
    valid=[shard(i) for i in range(0,128,32)]
    with torch.no_grad():
        loss(valid[0][:2],q,strengths(theta),prior,verify=True)
    def report(n):
        with torch.no_grad():
            g=strengths(theta)
            val=sum(float(loss(x,q,g,prior)) for x in valid)/4
            fixed=sum(float(loss(x,q,torch.full_like(g,.15),prior)) for x in valid)/4
            print(json.dumps(dict(trained=n,validation=val,fixed_with_new_queries=fixed,
                                  low=g.min().item(),mean=g.mean().item(),high=g.max().item())))
    report(0)
    trained=0
    for offset in range(128,20128,32):
        x=shard(offset)
        opt.zero_grad(set_to_none=True)
        g=strengths(theta)
        objective=loss(x,q,g,prior)*10000 + .02*((g-.15)/.07).square().mean()
        objective.backward()
        torch.nn.utils.clip_grad_norm_([q,theta],10.,error_if_nonfinite=True)
        opt.step()
        trained+=len(x)
        if trained%1600==0 or trained==20000:
            report(trained)
            torch.save(dict(q=q.detach(),theta=theta.detach(),trained=trained,opt=opt.state_dict()),OUT/"last.tmp")
            (OUT/"last.tmp").replace(OUT/"last.pt")
    with torch.no_grad():
        g=strengths(theta)
        loss(valid[-1][:4],q,g,prior,verify=True)
        assert trained==20000 and abs(g.mean().item()-.15)<1e-6 and g.std()>0
        for i,query in enumerate(q.detach(),1):
            assert not torch.equal(query,base[f"reads.{i}.query"])
            base[f"reads.{i}.query"]=query.clone()
        torch.save(dict(reads=base,strengths=g,trained=trained,manifest=DIGEST),OUT/"adaptive.tmp")
        (OUT/"adaptive.tmp").replace(OUT/"adaptive.pt")
        print(json.dumps(dict(complete=trained,groups=dict(Counter(r[0] for r in records[128:])),strengths=g.tolist())))


if __name__=="__main__":
    fit()
