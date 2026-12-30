"""Independent process replay with the predeclared primary pair only."""
import json
import hashlib
from pathlib import Path
import sys
import frontier_run as trial
import frontier_report as report

ROOT=trial.OUT
REPLAY=ROOT/"replay"
MODELS=("scaled","qwen")


def replay(label):
    REPLAY.mkdir(exist_ok=True)
    for name,digest in (("tasks",trial.TASKS),("tests",trial.TESTS)):
        path=ROOT/(name+".json")
        trial.check(path,digest)
        copy=REPLAY/path.name
        if not copy.exists():
            copy.write_bytes(path.read_bytes())
        trial.check(copy,digest)
    if (REPLAY/(label+".jsonl")).exists():
        raise FileExistsError(label)
    if label=="scaled":
        trial.OUT=REPLAY
        trial.gemma(label)
    elif label=="qwen":
        trial.qwen_eval.main(REPLAY,trial.TASKS,16384)
    else:
        raise ValueError(label)


def compare():
    items=json.loads((ROOT/"tasks.json").read_bytes())
    tests=json.loads((ROOT/"tests.json").read_bytes())
    assert report.gc.execute("def ident(x): return x","ident",[[7]])==[7]
    report.gc.TASKS.update({k:k+"(" for k in tests})
    report.OUT=REPLAY
    evidence={}
    scored=[]
    for label in MODELS:
        new=report.score(label,items,tests)
        old=[r for r in map(json.loads,(ROOT/"scores.jsonl").read_text().splitlines()) if r["model"]==label]
        def rows(d):
            return list(map(json.loads,(d/(label+".jsonl")).read_text().splitlines()))
        a,b=rows(ROOT),rows(REPLAY)
        assert len(a)==len(b)==len(old)==len(new)==60
        fields=("sha256","tokens","prompt_tokens","text","finish_reason","context","limit")
        def digest(records):
            raw=json.dumps([[r[k] for k in fields] for r in records],separators=(",",":")).encode()
            return hashlib.sha256(raw).hexdigest()
        evidence[label]=dict(original=digest(a),replay=digest(b),
          exact=sum(all(x[k]==y[k] for k in fields) for x,y in zip(a,b)),
          equal_scores=sum(x["passed"]==y["passed"] for x,y in zip(old,new)),
          correct={d:sum(v["passed"] for v in new if v["task"]==d) for d in ("reason","code","long")})
        scored.extend(new)
    (REPLAY/"scores.jsonl").write_text("".join(json.dumps(r)+"\n" for r in scored))
    (REPLAY/"comparison.json").write_text(json.dumps(evidence,indent=2)+"\n")
    print(json.dumps(evidence))


if __name__=="__main__":
    if sys.argv[1]=="compare":
        compare()
    else:
        replay(sys.argv[1])
