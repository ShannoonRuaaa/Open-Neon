"""One attempt, no retries. Compare the predeclared model pair only."""
from collections import Counter
import json
from math import comb
import random
import re
import statistics
import grade_challenge as gc
from confirm_run import OUT,ARMS,check,TASKS,TESTS


def integer(text):
    clean=re.sub(r"[*_`$]","",text.strip())
    m=re.search(r"(?im)^\s*(?:answer\s*:\s*)?([0-9]+(?:,[0-9]{3})*)\.?\s*\Z",clean)
    return int(m[1].replace(",","")) if m else None


def grade(label,items,cases):
    answers=list(map(json.loads,(OUT/(label+".jsonl")).read_text().splitlines()))
    assert len(answers)==len(items)==64
    results=[]
    for row,p in zip(answers,items):
        assert row["model"]==label
        assert all(row[k]==p[k] for k in ("task","key","answer","limit","sha256"))
        assert row["limit"] is None and row["context"]==4096
        assert 0<row["prompt_tokens"]<4096 and 0<=row["tokens"]<=4096-row["prompt_tokens"]+1
        if row["finish_reason"]=="length":
            assert row["prompt_tokens"]+row["tokens"]>=4095
        metrics={k:row[k] for k in ("model","task","key","limit","sha256","tokens","prompt_tokens",
                                    "finish_reason","vram_delta_mib","prefill","seconds","decode_steps")}
        if p["task"]=="code":
            result=gc.grade(row,cases)
            if "error" in result:
                print("grader",label,p["key"],result["error"][:90])
                result["error"]="execution or parse failure"
            metrics.update(result)
        else:
            value=integer(row["text"])
            metrics.update(passed=value==p["answer"],parsed=value is not None)
        results.append(metrics)
    return results


def paired(a,b,domain):
    # Resample problem families rather than treating variants as independent.
    differences={}
    w=l=0
    for x,y in zip(a,b):
        if x["task"]!=domain:
            continue
        diff=int(x["passed"])-int(y["passed"])
        differences.setdefault(x["key"].split("-")[-1],[]).append(diff)
        w+=diff==1
        l+=diff==-1
    families=list(differences.values())
    rng=random.Random(1510740)
    boot=sorted(statistics.mean(d for group in rng.choices(families,k=len(families)) for d in group)
                for _ in range(10000))
    return dict(wins=w,losses=l,families=len(families),bootstrap95=[boot[249],boot[9749]])


def main():
    check(OUT/"tasks.json",TASKS)
    check(OUT/"tests.json",TESTS)
    items=json.loads((OUT/"tasks.json").read_bytes())
    cases=json.loads((OUT/"tests.json").read_bytes())
    assert gc.execute("def ident(x): return x","ident",[[7]])==[7]
    assert not set(cases)&set(gc.ADVANCED)
    gc.TASKS.update({key:key+"(" for key in cases})
    scores={label:grade(label,items,cases) for label in ARMS}
    summary={}
    domains=["reason","code","long"]
    for label,rows in scores.items():
        summary[label]={}
        for domain in domains:
            part=[x for x in rows if x["task"]==domain]
            summary[label][domain]=dict(correct=sum(x["passed"] for x in part),total=len(part),
                capped=sum(x["finish_reason"]=="length" for x in part),
                median_steps_s=round(statistics.median(x["decode_steps"]/x["seconds"] for x in part),2))
        summary[label]["max_sampled_delta_mib"]=max(x["vram_delta_mib"] for x in rows)
    summary["paired"]={d:paired(scores["fixed15"],scores["qwen"],d) for d in domains}
    (OUT/"scores.jsonl").write_text("".join(json.dumps(v)+"\n" for rows in scores.values() for v in rows))
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary))


if __name__=="__main__":
    main()
