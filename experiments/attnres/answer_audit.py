"""Check generated answers independently and audit the supervised checkpoint."""
from collections import Counter
import hashlib
import json
import re
import sys
import torch
from answer_fit import ROOT, OUT, MANIFEST, load


def solve(p):
    nums=list(map(int,re.findall(r"\d+",p)))
    if p.startswith("Last digit"):
        a,b,d=nums
        return int(str(a*b+d)[-1])
    if p.startswith("Remainder"):
        a,b,d=nums
        return divmod(a+b,d)[1]
    if p.startswith("How many"):
        a,b,d=nums
        return sum(i%a==0 for i in range(b,d+1))
    if p.startswith("Starting"):
        a,b,d=nums
        return int(str(a+sum([b]*d))[-1])
    if p.startswith("Which"):
        return next(i+1 for i,t in enumerate(nums[1:9]) if t==nums[0])
    if p.startswith("Python"):
        v=nums[:8]
        if " ^ " in p:
            a,b,d,_=nums
            return int(str((a^b)^d)[-1])
        if ".index" in p:
            return next(i for i,t in enumerate(v) if t==nums[8])
        if "sum(" in p:
            return int(str(sum(t for i,t in enumerate(v) if i<nums[8]))[-1])
        if "sorted" in p:
            return [k for k in range(10) if k in v][nums[8]]
        return v[nums[8]]
    return next(t for k,t in reversed(list(zip(nums[::2],nums[1::2]))) if k==nums[-1])


def audit():
    from answer_collect import examples
    rows=examples()
    raw=(OUT/"manifest.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==MANIFEST
    enc=json.loads(raw)
    assert len(rows)==len(enc)==len(set(p for _,p,_ in rows))==20192
    for (k,p,y),item in zip(rows,enc):
        assert [k,solve(p)]==item[:2]==[k,y],p
    result=dict(checked=len(rows),train=Counter(r[0] for r in rows[192:]),
                validation=Counter(r[0] for r in rows[:192]),digits=Counter(r[2] for r in rows[192:]),
                min_tokens=min(len(r[3]) for r in enc),max_tokens=max(len(r[3]) for r in enc),
                tokens=sum(len(r[3]) for r in enc[192:]),manifest=MANIFEST)
    if "--data" in sys.argv:
        print(json.dumps(result))
        return
    before=load(ROOT/"adaptive15/adaptive.pt")
    path=OUT/"supervised.pt"
    after=load(path)
    assert after["trained"]==20000 and after["manifest"]==MANIFEST
    assert set(before["reads"])==set(after["reads"])
    changes={k for k,v in before["reads"].items() if not torch.equal(after["reads"][k],v)}
    assert changes=={f"reads.{i}.query" for i in range(1,61)}
    g=after["strengths"]
    assert (g!=before["strengths"]).all() and abs(g.mean().item()-.15)<1e-6
    assert len(list(OUT.glob("batch*.pt")))==631
    result.update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  min_gate=g.min().item(),max_gate=g.max().item(),mean_gate=g.mean().item(),
                  changed_queries=len(changes),changed_gates=g.numel())
    (OUT/"audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


if __name__=="__main__":
    audit()
