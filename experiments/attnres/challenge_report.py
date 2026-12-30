"""Validate matching runs, score in Bubblewrap and export metrics only."""
import collections
import copy
import itertools
import json
from pathlib import Path
import statistics
import sys

from challenge import TASKS, ADVANCED
from grade_challenge import grade, cases, advanced_cases, execute

MODELS = ("gemma","baseline","candidate")


def summarize(records):
    for label in MODELS:
        rows = [r for r in records if r["model"] == label]
        for task in sorted({r["task"] for r in rows}):
            subset = [r for r in rows if r["task"]==task]
            print(label,task,sum(r["passed"] for r in subset),len(subset),
                  "cut",sum(r["finish_reason"]=="length" for r in subset),
                  "median prefill",round(statistics.median(r["prefill"] for r in subset),3))


def score(root, count, models=MODELS, runs=None, fixed_extra=None):
    if execute("def identity(x): return x","identity",[[13]]) != [13]:
        raise RuntimeError("sandbox did not pass smoke test")
    tests = collections.defaultdict(list)
    for task,args,expected in itertools.chain(cases(),advanced_cases()):
        tests[task].append(copy.deepcopy((args,expected)))
    if set(tests) != set(TASKS) | set(ADVANCED):
        raise ValueError("missing coding task")
    if sum(map(len,tests.values())) != 1066:
        raise ValueError("unexpected number of test cases")
    for (grid,),expected in tests["rectangle"]:
        widths=[0]*len(grid[0]) if grid else []
        best=0
        for row in grid:
            widths=[(w+1)*v for w,v in zip(widths,row)]
            for j in range(len(row)):
                for k in range(j+1,len(row)+1):
                    best=max(best,min(widths[j:k])*(k-j))
        if best!=expected:
            raise ValueError("rectangle input and reference answer disagree")
    records = []
    for i in range(1,count+1):
        rows = (runs[i] if runs is not None else
                list(map(json.loads,(root/f"challenge{i:02d}.jsonl").read_text().splitlines())))
        # Comparisons to the original challenge retain its fixed retry selection.
        targets = [61,16,12,3 if runs is not None else len({r["key"] for r in records if r["run"]==2 and r["finish_reason"]=="length"})]
        if i==5:
            fixed={r["key"] for r in records if r["run"]==4}
            extra={r["key"] for r in records if r["run"]<4 and r["task"] in ("code","explain")
                   and r["finish_reason"]=="length"}-fixed
            if fixed_extra is not None:
                extra=fixed_extra
            if {r["key"] for r in rows}!=extra:
                raise ValueError("unexpected extra retries")
            targets.append(len(extra))
        if len(rows)!=len(models)*targets[i-1]:
            raise ValueError(f"incomplete run {i}: {len(rows)}")
        signatures=[]
        for label in models:
            matched = [r for r in rows if r["model"]==label]
            signature = [(r["key"],r["task"],r["prompt_tokens"],r["answer"]) for r in matched]
            if len(set(signature))!=targets[i-1] or (signatures and signature!=signatures[0]):
                raise ValueError("inconsistent prompts or order")
            signatures.append(signature)
        for r in rows:
            metrics = {k:r[k] for k in ("model","task","key","prompt_tokens","tokens","finish_reason","prefill","decode_steps","seconds")}
            result=grade(r,tests)
            if "error" in result and r["finish_reason"]!="length":
                print(r["model"],r["key"],result["error"],file=sys.stderr)
            if "error" in result:
                result["error"]="could not execute"
            records.append(dict(run=i,**metrics,**result))
    return records


if __name__=="__main__":
    data=score(Path(sys.argv[1]),int(sys.argv[2]))
    target=Path(sys.argv[3])
    target.write_text("".join(json.dumps(r)+"\n" for r in data))
    first=[r for r in data if r["run"]!=4]
    summarize(first)
    retry={(r["model"],r["task"],r["key"]):r for r in data if r["run"]==4}
    if retry:
        print("With longer-budget diagnostic substituted for matched tasks")
        summarize([retry.get((r["model"],r["task"],r["key"]),r)
                   for r in first if r["task"] in ("explain","code")])
