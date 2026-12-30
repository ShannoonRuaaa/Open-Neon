"""Full-vocabulary CE through frozen output weights and cached native branches."""
import ctypes as C
import hashlib
import json
import sys
import time
from collections import Counter

import torch
import torch.nn.functional as F
from adaptive_fit import ROOT,load,strengths

OUT=ROOT/"answer15"
MODEL=b".local/models/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf"
MANIFEST="a9bc9feadde49af32f77ca50155cdc6cb6aa0a092e6ee403fcfa0ccacb0e7654"


def head():
    norm=torch.empty(2816)
    w=torch.empty(262144,2816)
    lib=C.CDLL(str(ROOT/"answer_head.so"))
    lib.read_head.argtypes=[C.c_char_p,C.c_void_p,C.c_void_p]
    if lib.read_head(MODEL,norm.data_ptr(),w.data_ptr()):
        raise RuntimeError("output weight load failed")
    def project(h):
        h=h*torch.rsqrt(h.square().mean(-1,keepdim=True)+1e-6)*norm
        return 30*torch.tanh(F.linear(h,w)/30)
    return project


def hidden(x,q,g,prior):
    native=prior[1:]
    keys=x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)
    scores=(keys@(q*.1).T).transpose(1,2)+native.log()
    weights=scores.softmax(-1)*native.sum(-1,keepdim=True)
    # Only the last row of the causal transfer matrix reaches the output.
    acc=((1-g)*prior.diag()[1:]).log().cumsum(0)
    coeff=(acc[-1]-acc).exp()*g
    delta=coeff@(weights-native)
    return ((native[-1]+delta).unsqueeze(1)@x).squeeze(1)


def batch(start):
    path=OUT/f"batch{start:05d}.pt"
    until=time.monotonic()+180
    while not path.exists():
        if time.monotonic()>until:
            raise TimeoutError(path)
        time.sleep(.5)
    return load(path).transpose(0,1).float().contiguous()


def run():
    torch.set_num_threads(5)
    torch.manual_seed(740151)
    raw=(OUT/"manifest.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==MANIFEST
    rows=json.loads(raw)
    assert len(rows)==len(set(tuple(r[3]) for r in rows))==20192
    labels=torch.tensor([r[2] for r in rows])
    state=load(ROOT/"adaptive15/adaptive.pt")
    prior=load(ROOT/"progress01/prior.pt")
    q0=torch.stack([state["reads"][f"reads.{i}.query"] for i in range(1,61)])
    g0=state["strengths"]
    q=torch.nn.Parameter(q0.clone())
    # Centered logit perturbations maintain the original mean and a safe range.
    theta=torch.nn.Parameter(torch.zeros_like(g0))
    def gates():
        return g0+0.5*(strengths(theta)-.15)
    project=head()
    x=batch(0)
    ref=load(OUT/"reference.pt")
    native=project(prior[-1]@x[:len(ref)])
    cosine=F.cosine_similarity(native,ref)
    print(json.dumps(dict(cosine=cosine.tolist(),rmse=(native-ref).square().mean().sqrt().item(),
                          top_match=(native.argmax(-1)==ref.argmax(-1)).tolist())))
    assert cosine.min()>.995
    with torch.no_grad():
        s=x[:,0]
        for i in range(60):
            v=x[:,:i+2]
            k=v*torch.rsqrt(v.square().mean(-1,keepdim=True)+1e-6)
            w=(k@(.1*q[i])+prior[i+1,:i+2].log()).softmax(-1)
            read=(w.unsqueeze(1)@v).squeeze(1)*prior[i+1].sum()
            s=((s+x[:,i+1])*prior[i+1,i+1]).lerp(read,g0[i])
        torch.testing.assert_close(s,hidden(x,q,gates(),prior),atol=1e-4,rtol=1e-4)
    def forward(i):
        return project(hidden(batch(i),q,gates(),prior))
    @torch.no_grad()
    def validate(n):
        loss=0.
        correct=0
        for i in range(0,192,32):
            logits=forward(i)
            y=labels[i:i+32]
            loss+=F.cross_entropy(logits,y).item()/6
            correct+=int((logits.argmax(-1)==y).sum())
        print(json.dumps(dict(trained=n,validation_ce=loss,correct=correct,total=192,
                              low=gates().min().item(),high=gates().max().item())))
    if "--check" in sys.argv:
        F.cross_entropy(forward(192),labels[192:224]).backward()
        print("CE gradients",q.grad.norm().item(),theta.grad.norm().item())
        return
    if (OUT/"supervised.pt").exists():
        raise RuntimeError("already trained")
    opt=torch.optim.Adam([dict(params=[q],lr=.00003),dict(params=[theta],lr=.003)])
    validate(0)
    for i in range(192,20192,32):
        opt.zero_grad(set_to_none=True)
        ce=F.cross_entropy(forward(i),labels[i:i+32])
        loss=ce+.005*((q-q0)/.001).square().mean()+.01*theta.square().mean()
        loss.backward()
        if i==192:
            assert q.grad.norm()>0 and theta.grad.norm()>0
        torch.nn.utils.clip_grad_norm_([q,theta],1.,error_if_nonfinite=True)
        opt.step()
        n=i-160
        if n%1600==0 or n==20000:
            validate(n)
            torch.save(dict(q=q.detach(),theta=theta.detach(),trained=n,opt=opt.state_dict()),OUT/"last.tmp")
            (OUT/"last.tmp").replace(OUT/"last.pt")
    g=gates().detach()
    assert n==20000 and abs(g.mean().item()-.15)<1e-6 and (g!=g0).all()
    assert q.isfinite().all() and (q!=q0).any(1).all()
    for j,row in enumerate(q.detach(),1):
        state["reads"][f"reads.{j}.query"]=row.clone()
    state.update(strengths=g,manifest=MANIFEST,trained=n,objective="answer_ce")
    torch.save(state,OUT/"supervised.tmp")
    (OUT/"supervised.tmp").replace(OUT/"supervised.pt")
    print(json.dumps(dict(complete=n,groups=dict(Counter(r[0] for r in rows[192:])),
                          mean=g.mean().item(),strengths=g.tolist())))


if __name__=="__main__":
    run()
