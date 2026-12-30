"""Predeclared fixed 15% comparison against Qwen4 and native Gemma."""
import fcntl
import hashlib
import json
from pathlib import Path
import sys

import qwen_eval
from confirm_tasks import OUT

TASKS="65a35b13d88fed4d116f7d8817da48f377db16b6210b95f6d27e70e72f50de2d"
TESTS="bf88ee61925c41134527dd02f57c1cbdd69ffd35cb425d2fdbaf3edd0e9d2e0f"
ROOT=Path(".local/experiment")
GGUF=Path(".local/models/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf")
WEIGHTS={
    GGUF:"babd1e389d386352f71600765d37390f7dc993fbfad6725caccf996ffe34aecf",
    ROOT/"sm120.so":"2c3f3c771499cc202517b28e1263bf8358d9532538179fbb85f9046cbc6a43c9",
    ROOT/"progress02/stage2.pt":"5ce19d9a94f767efdef0bbce47f65f172c9bade1d793c803a39bab6625edf34d",
    ROOT/"progress01/prior.pt":"7ec401e83a928790626ad14b7382db5f6b71f2df5657145aebfb5a42bd25f0da",
    ROOT/"answer15/supervised.pt":"a283a360146bbb84c39032b145c80db33b6aeeb76cbd2400d9848e866c5306f2",
    qwen_eval.RT/"llama-server":"87c58b3e41d1fb8cb06cdbecf46631cf59029ff8da7380b9e832445b1a498ab1",
    qwen_eval.RT/"libllama.so":"2b6c5e8b9d84641902ec722ea8435fb51b0636ce15d3502483275ee577cef651",
}
ARMS=("fixed15","qwen","native","supervised")


def check(path,sha):
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=sha:
            raise ValueError(f"unexpected digest for {path}")


def gemma(label):
    import blackwell as b
    from blackwell import c,lib,torch
    rows=json.loads((OUT/"tasks.json").read_bytes())
    mode="native" if label=="native" else "gpu"
    if mode=="gpu":
        c.adapter.mode="full"
        if label=="supervised":
            b.load_adaptive(True)
        else:
            c.adapter.load_state_dict(torch.load(ROOT/"progress02/stage2.pt",weights_only=True))
        c.adapter.prior=torch.load(ROOT/"progress01/prior.pt",weights_only=True)
        with torch.no_grad():
            for layer in c.adapter.reads:
                layer.query.mul_(.1)
    free=qwen_eval.gpu()
    if free<13900:
        raise RuntimeError("GPU busy")
    b.capacity=4096
    lib.enable_long_context()
    c.vocab=lib.load_model(bytes(GGUF),bytes(qwen_eval.RT))
    if c.vocab!=262144:
        raise RuntimeError("Gemma load failed")
    try:
        b.configure(mode,.15)
        dest=OUT/(label+".jsonl")
        tmp=dest.with_suffix(".partial")
        done=list(map(json.loads,tmp.read_text().splitlines())) if tmp.exists() else []
        for i,v in enumerate(done):
            assert v["sha256"]==rows[i]["sha256"] and v["model"]==label
        with tmp.open("a") as f:
            for i,row in enumerate(rows[len(done):],len(done)+1):
                result=b.generate(row["prompt"],mode,.15,row["limit"])
                assert result["prompt_tokens"]==row["prompt_tokens"]
                info={k:v for k,v in row.items() if k!="prompt"}
                info.update(model=label,context=4096,vram_delta_mib=free-qwen_eval.gpu(),**result)
                print(json.dumps(info),file=f,flush=True)
                print(label,i,row["key"],result["tokens"],info["vram_delta_mib"])
        assert len(tmp.read_text().splitlines())==len(rows)
        tmp.rename(dest)
    finally:
        lib.shutdown_model()


if __name__=="__main__":
    label=sys.argv[1]
    check(OUT/"tasks.json",TASKS)
    check(OUT/"tests.json",TESTS)
    if label=="verify":
        for p,sha in WEIGHTS.items():
            check(p,sha)
        print("verified",len(WEIGHTS))
    elif label in ARMS:
        if (OUT/(label+".jsonl")).exists():
            raise FileExistsError(label)
        if label=="qwen":
            qwen_eval.main(OUT,TASKS)
        else:
            gemma(label)
    else:
        raise ValueError(label)
