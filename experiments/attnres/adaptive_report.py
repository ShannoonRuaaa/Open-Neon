"""Score the five matched arms. Export metrics only, never model source code."""
import json
from pathlib import Path
import statistics
import sys

from challenge_report import score

ROOT=Path(".local/experiment/adaptive15/challenge")
ARMS=("gemma","baseline","candidate","trained25","adaptive")


def evaluate(arms):
    runs={i:[] for i in range(1,6)}
    for arm in arms:
        rows=list(map(json.loads,(ROOT/(arm+".jsonl")).read_text().splitlines()))
        assert len(rows)==94 and all(r["model"]==arm for r in rows)
        for row in rows:
            runs[row["run"]].append(row)
    scored=score(ROOT,5,models=arms,runs=runs,fixed_extra={"decode","9-game"})
    for arm in arms:
        selected=[r for r in scored if r["model"]==arm]
        first=[r for r in selected if r["run"]<=3]
        retries={(r["task"],r["key"]):r for r in selected if r["run"]>3}
        assert len(retries)==5
        summary={}
        for task in ("reason","explain","code","long","paired"):
            part=[r for r in first if r["task"]==task]
            summary[task]=sum(r["passed"] for r in part)
            if task in ("code","explain"):
                summary[task+"_retry"]=sum(retries.get((task,r["key"]),r)["passed"] for r in part)
        summary["capped"]=[r["key"] for r in first if r["finish_reason"]=="length"]
        summary["median_tps"]=round(statistics.median(r["decode_steps"]/r["seconds"] for r in first if r["task"]=="code"),2)
        print(arm,summary)
    return scored


if __name__=="__main__":
    if "--supervised" in sys.argv:
        ROOT=Path(".local/experiment/answer15/challenge")
        ARMS=ARMS+("supervised",)
    refs="--references" in sys.argv
    scores=evaluate(ARMS[:-1] if refs else ARMS)
    (ROOT/("reference-scores.jsonl" if refs else "scores.jsonl")).write_text(
        "".join(json.dumps(r)+"\n" for r in scores))
