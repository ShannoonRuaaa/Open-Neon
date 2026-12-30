"""Check same-task pairing before grading, then export metrics without model text."""
import json
import statistics
import sys
from pathlib import Path
from challenge_report import MODELS, score

NAMES=MODELS+("trained25","trained30","trained40")
ROOT=Path(".local/experiment/higher")


def report(labels,extended=False):
    runs={i:[] for i in range(1,5)}
    for label in labels:
        rows=list(map(json.loads,(ROOT/(label+".jsonl")).read_text().splitlines()))
        if len(rows)!=92 or any(r["model"]!=label for r in rows):
            raise ValueError(label)
        for r in rows:
            runs[r["run"]].append(r)
    if extended:
        runs[5]=[r for label in labels for r in map(json.loads,(ROOT/(label+".extra.jsonl")).read_text().splitlines())]
    scores=score(ROOT,len(runs),models=labels,runs=runs)
    for label in labels:
        rows=[r for r in scores if r["model"]==label]
        first=[r for r in rows if r["run"]<4]
        retry={r["key"]:r for r in rows if r["run"]==4}
        if set(retry)!={"walk","5-ordering","6-elimination"}:
            raise RuntimeError("retry mismatch")
        retry.update((r["key"],r) for r in rows if r["run"]==5)
        summary={}
        for task in ("reason","explain","code","long","paired"):
            group=[r for r in first if r["task"]==task]
            summary[task]=sum(r["passed"] for r in group)
            if task in ("code","explain"):
                summary[task+"_retry"]=sum(retry.get(r["key"],r)["passed"] for r in group)
        summary["capped"]=[r["key"] for r in first if r["finish_reason"]=="length"]
        summary["tps"]=round(statistics.median(r["decode_steps"]/r["seconds"] for r in first if r["task"]=="code"),2)
        print(label,summary,flush=True)
    return scores


if __name__=="__main__":
    extended="--extended" in sys.argv
    labels=NAMES if extended or len(sys.argv)==1 else NAMES[:int(sys.argv[1])]
    output=report(labels,extended)
    name="scores.jsonl" if labels==NAMES else "partial.jsonl"
    (ROOT/name).write_text("".join(json.dumps(row)+"\n" for row in output))
