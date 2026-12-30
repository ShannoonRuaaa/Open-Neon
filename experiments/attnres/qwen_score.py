"""Grade Qwen4 through the same functional sandbox as the six Gemma arms."""
import hashlib
import json
import re
import statistics
from collections import Counter

from challenge_report import score
from qwen_eval import PROMPTS
from qwen_fetch import REV
from qwen_tasks import OUT,ROOT,ARMS


def numeric(rows):
    result={}
    for task in ("reason","long","paired"):
        subset=[r for r in rows if r["task"]==task and r["run"]<=3]
        exact=normalized=0
        for r in subset:
            text=r["text"].strip()
            target=str(r["answer"])
            exact+=text==target
            m=re.fullmatch(r"(\*\*|__|\x60)([0-9]+)\1",text)
            normalized+=(m[2] if m else text)==target
        result[task]=dict(total=len(subset),exact=exact,normalized=normalized,
                          capped=sum(r["finish_reason"]=="length" for r in subset))
    return result


def summarize(name,records):
    first=[r for r in records if r["run"]<4]
    repeat={(r["task"],r["key"]):r for r in records if r["run"]>3}
    assert len(first)==89 and len(repeat)==5
    def counts(rows):
        return dict(Counter(r["task"] for r in rows if r["passed"]))
    code=[r for r in first if r["task"]=="code"]
    print(name,counts(first),counts([repeat.get((r["task"],r["key"]),r) for r in first]),
          round(statistics.median(r["decode_steps"]/r["seconds"] for r in code),2))


def main():
    raw=(OUT/"tasks.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==PROMPTS
    rows=list(map(json.loads,(OUT/"qwen.jsonl").read_text().splitlines()))
    assert len(rows)==94
    for row,p in zip(rows,json.loads(raw)):
        assert row["revision"]==REV and row["model"]=="qwen"
        assert all(row[k]==p[k] for k in ("run","task","key","answer","sha256","limit"))
        assert 0<row["prompt_tokens"]<=row.get("context",4096)-row["limit"] and 0<=row["tokens"]<=row["limit"]
    runs={i:[r for r in rows if r["run"]==i] for i in range(1,6)}
    graded=score(OUT,5,models=("qwen",),runs=runs,fixed_extra={"decode","9-game"})
    refs=list(map(json.loads,(ROOT/"answer15/challenge/scores.jsonl").read_text().splitlines()))
    diagnostics={"qwen":numeric(rows)}
    for label in ARMS:
        path=ROOT/f"answer15/challenge/{label}.jsonl"
        diagnostics[label]=numeric(list(map(json.loads,path.read_text().splitlines())))
        arm=[r for r in refs if r["model"]==label]
        assert len(arm)==len(graded)
        assert all((a["run"],a["task"],a["key"])==(b["run"],b["task"],b["key"]) for a,b in zip(arm,graded))
        summarize(label,arm)
    summarize("qwen",graded)
    (OUT/"numeric.json").write_text(json.dumps(diagnostics,indent=2)+"\n")
    for result,row in zip(graded,rows):
        result.update(vram_delta_mib=row["vram_delta_mib"],sha256=row["sha256"],context=row.get("context",4096))
    (OUT/"scores.jsonl").write_text("".join(json.dumps(r)+"\n" for r in graded))
    print("maximum sampled device usage increase (MiB)",max(r["vram_delta_mib"] for r in rows))


if __name__=="__main__":
    main()
