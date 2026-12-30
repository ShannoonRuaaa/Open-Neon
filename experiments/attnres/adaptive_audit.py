"""Audit the final checkpoint, sample split and effect of each adaptive component."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
from adaptive_fit import ROOT, OUT, DIGEST, load, loss, shard


@torch.no_grad()
def audit():
    torch.set_num_threads(2)
    manifest=(OUT/"manifest.json").read_bytes()
    assert hashlib.sha256(manifest).hexdigest()==DIGEST
    records=json.loads(manifest)
    assert len(records)==len(set(r[2] for r in records))==20128
    assert len(list(OUT.glob("batch*.pt")))==629
    old={i for offset in range(0,1536,32)
         for i in load(ROOT/f"progress01/trace{offset:04d}.pt")[2]}
    def previous(r):
        return r[0]=="dolly" and r[1] in old
    def summary(rows):
        return dict(count=len(rows),sources=dict(Counter(r[0] for r in rows)),
                    tokens=sum(r[3] for r in rows),prior_overlap=sum(map(previous,rows)))
    base=load(ROOT/"progress02/stage2.pt")
    prior=load(ROOT/"progress01/prior.pt")
    result=load(OUT/"adaptive.pt")
    assert result["manifest"]==DIGEST and result["trained"]==20000
    fitted=result["reads"]
    changed={k for k in base if not torch.equal(base[k],fitted[k])}
    assert changed=={f"reads.{i}.query" for i in range(1,61)}
    def queries(weights):
        return torch.stack([weights[f"reads.{i}.query"] for i in range(1,61)])
    before,after=queries(base),queries(fitted)
    g=result["strengths"]
    assert g.shape==(60,) and torch.isfinite(g).all() and (g!=.15).all()
    assert torch.isfinite(after).all() and abs(g.mean().item()-.15)<1e-6
    fixed=torch.full_like(g,.15)
    valid=torch.cat([shard(i) for i in range(0,128,32)])
    keep=[i for i,r in enumerate(records[:128]) if not previous(r)]
    def ablate(x):
        return {label:loss(x,q,a,prior).item() for label,q,a in [
            ("fixed15",before,fixed),("gates_only",before,g),
            ("queries_only",after,fixed),("adaptive",after,g)]}
    report=dict(train=summary(records[128:]),validation=summary(records[:128]),
        clean_count=len(keep),validation_error=ablate(valid),clean_error=ablate(valid[keep]),
        trainable=after.numel()+g.numel(),mean=g.mean().item(),
        attention_mean=g[::2].mean().item(),ffn_mean=g[1::2].mean().item(),
        minimum=g.min().item(),maximum=g.max().item(),
        checkpoint_sha256=hashlib.sha256((OUT/"adaptive.pt").read_bytes()).hexdigest())
    print(json.dumps(report,indent=2))
    (OUT/"audit.json").write_text(json.dumps(report,indent=2)+"\n")
    with (OUT/"strengths.csv").open("w") as f:
        f.write("layer,after_attention,after_ffn\n")
        for i in range(30):
            f.write(f"{i+1},{float(g[2*i]):.8f},{float(g[2*i+1]):.8f}\n")


if __name__=="__main__":
    audit()
