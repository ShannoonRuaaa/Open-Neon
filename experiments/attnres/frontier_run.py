"""Run independent trial 02. No answer length limit beyond the physical KV window."""
import hashlib
import json
import sys

from confirm_run import ROOT,WEIGHTS,check
from frontier_tasks import OUT
import qwen_eval

ARM=("scaled","qwen","supervised","native")
TASKS="5eb5eeeb970c3dc28cb856fa96a12641d3e8220ddbd818d8f031ec4f73b6e791"
TESTS="7767857cc0be35f880a11c895053bb11d87818c5497fd1eeb5247d4357da4b81"
CANDIDATE=ROOT/"scale01/selected.pt"
PIN={**WEIGHTS,ROOT/"sm120.so":"6570c2e323ac97f00ed9b08d9c06dc93d6013c197c6bf7bf00727757f651621a",
     CANDIDATE:"a6bb63c021e2d12120f3804d1ee198402309834d752d36d7e082ba1a6358787c"}


def gemma(label):
    import blackwell as b
    from blackwell import lib,c,torch
    from scale_calibration import load,setup
    free=qwen_eval.gpu()
    mode="native" if label=="native" else "gpu"
    if mode=="gpu":
        setup(1.)
        if label=="scaled":
            state=torch.load(CANDIDATE,weights_only=True)
            assert state["scale"]==.5
            assert torch.equal(c.adapter.site_strengths*.5,state["strengths"])
            assert len(c.adapter.reads)==61
            for j,layer in enumerate(c.adapter.reads):
                assert torch.equal(layer.query,state["reads"][f"reads.{j}.query"]*.1)
            c.adapter.site_strengths=state["strengths"].contiguous()
    rows=json.loads((OUT/"tasks.json").read_bytes())
    load()
    try:
        b.configure(mode,.15)
        assert lib.active_window()==16384==b.capacity
        tmp=OUT/(label+".partial")
        done=list(map(json.loads,tmp.read_text().splitlines())) if tmp.exists() else []
        for item,v in zip(rows,done):
            assert v["sha256"]==item["sha256"] and v["model"]==label and v["context"]==16384
        with tmp.open("a") as f:
            for i,r in enumerate(rows[len(done):],len(done)+1):
                result=b.generate(r["prompt"],mode,.15,None)
                assert result["prompt_tokens"]==r["prompt_tokens"]
                info={k:v for k,v in r.items() if k!="prompt"}
                info.update(model=label,context=16384,vram_delta_mib=free-qwen_eval.gpu(),**result)
                print(json.dumps(info),file=f,flush=True)
                print(label,i,r["key"],result["tokens"],info["vram_delta_mib"])
        assert len(tmp.read_text().splitlines())==len(rows)
        tmp.rename(OUT/(label+".jsonl"))
    finally:
        lib.shutdown_model()


if __name__=="__main__":
    arm=sys.argv[1]
    check(OUT/"tasks.json",TASKS)
    check(OUT/"tests.json",TESTS)
    if arm=="verify":
        for path,sha in PIN.items():
            check(path,sha)
        print("verified",len(PIN))
    elif arm in ARM:
        if (OUT/(arm+".jsonl")).exists():
            raise FileExistsError(arm)
        if arm=="qwen":
            qwen_eval.main(OUT,TASKS,16384)
        else:
            gemma(arm)
    else:
        raise ValueError(arm)
