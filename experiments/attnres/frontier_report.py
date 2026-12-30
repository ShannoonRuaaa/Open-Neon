"""Matched first attempts only. No answer-dependent choice of implementations."""
import json
import re
import statistics
from confirm_report import integer,paired
from frontier_run import ARM,OUT,check,TASKS,TESTS
import grade_challenge as gc


def score(label,items,tests):
    raw=list(map(json.loads,(OUT/(label+".jsonl")).read_text().splitlines()))
    assert len(raw)==len(items)==60
    scores=[]
    for row,item in zip(raw,items):
        assert row["model"]==label and row["context"]==16384 and row["limit"] is None
        assert all(row[k]==item[k] for k in ("key","task","sha256","answer"))
        assert 0<row["prompt_tokens"]<16384 and 0<=row["tokens"]<=16385-row["prompt_tokens"]
        if row["finish_reason"]=="length":
            assert row["tokens"]+row["prompt_tokens"]>=16383
        s={k:row[k] for k in ("key","model","task","sha256","tokens","prompt_tokens","finish_reason",
                              "seconds","decode_steps","prefill","vram_delta_mib")}
        if item["task"]=="code":
            blocks=re.findall(r"(?ims)^[ \t]*\x60{3}(?:python3?|py)?[ \t]*\n(.*?)^[ \t]*\x60{3}[ \t]*$",row["text"])
            s["blocks"]=len(blocks)
            selected=blocks[-1] if blocks else row["text"]
            answer=gc.grade({**row,"text":selected},tests)
            if "error" in answer:
                print("grader",label,item["key"],answer["error"][:100])
                answer["error"]="parse or execution failure"
            s.update(answer)
        else:
            n=integer(row["text"])
            s.update(passed=n==item["answer"],parsed=n is not None)
        scores.append(s)
    return scores


def main():
    check(OUT/"tasks.json",TASKS)
    check(OUT/"tests.json",TESTS)
    items=json.loads((OUT/"tasks.json").read_bytes())
    cases=json.loads((OUT/"tests.json").read_bytes())
    assert gc.execute("def ident(x): return x","ident",[[7]])==[7]
    assert not set(cases)&set(gc.ADVANCED)
    gc.TASKS.update({k:k+"(" for k in cases})
    scores={name:score(name,items,cases) for name in ARM}
    summary={}
    for name,rows in scores.items():
        s={"peak_sampled_mib":max(v["vram_delta_mib"] for v in rows)}
        for domain in ("reason","code","long"):
            part=[v for v in rows if v["task"]==domain]
            s[domain]=dict(correct=sum(v["passed"] for v in part),total=len(part),
                 exhausted=sum(v["finish_reason"]=="length" for v in part),
                 median_steps_s=round(statistics.median(v["decode_steps"]/v["seconds"] for v in part),2),
                 median_prefill_s=round(statistics.median(v["prefill"] for v in part),3))
        summary[name]=s
    summary["paired"]={d:paired(scores["scaled"],scores["qwen"],d) for d in ("reason","code","long")}
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    (OUT/"scores.jsonl").write_text("".join(json.dumps(v)+"\n" for rows in scores.values() for v in rows))
    print(json.dumps(summary))


if __name__=="__main__":
    main()
