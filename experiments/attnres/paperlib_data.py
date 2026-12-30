"""Build a provenance-preserving PaperLib Euclidean proof-completion corpus."""
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.request import urlopen
from urllib.parse import quote

REV="829bf655c57354b315b04986a4be2a6d4e7388a4"
API="https://api.github.com/repos/google-deepmind/formal-papers/"
BASE=f"https://raw.githubusercontent.com/google-deepmind/formal-papers/{REV}/"
FOLDER="PaperLib/Geometry/Euclidean/"
OUT=Path(".local/experiment/paperlib01")


def fetch(url):
    for i in range(4):
        try:
            with urlopen(url,timeout=25) as f:
                return f.read()
        except OSError:
            if i==3:
                raise
            time.sleep(2**i)


def sources():
    root=OUT/"sources"
    root.mkdir(exist_ok=True)
    meta=OUT/"index.json"
    if not meta.exists():
        dirs=json.loads(fetch(API+"contents/PaperLib/Geometry?ref="+REV))
        sha=next(d["sha"] for d in dirs if d["name"]=="Euclidean")
        tree=json.loads(fetch(API+"git/trees/"+sha+"?recursive=1"))
        assert tree["sha"]==sha and not tree["truncated"]
        meta.write_text(json.dumps(dict(rev=REV,tree=tree["tree"]),indent=2))
    data=json.loads(meta.read_bytes())
    assert data["rev"]==REV
    if not (OUT/"LICENSE").exists():
        (OUT/"LICENSE").write_bytes(fetch(BASE+"LICENSE"))
    for obj in data["tree"]:
        if obj["type"]!="blob" or not obj["path"].endswith(".lean"):
            continue
        name=obj["path"]
        path=(root/name).resolve()
        assert path.is_relative_to(root.resolve()) and obj["size"]<2_000_000
        raw=path.read_bytes() if path.exists() else fetch(BASE+FOLDER+quote(name))
        assert hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()==obj["sha"]
        if not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(raw)
        yield name,raw.decode(),obj["sha"]


def extract(name,source,sha):
    # Only short contiguous top-level tactic proofs. Exclude comments,
    # snippets with nested declarations and explicit proof gaps.
    if re.search(r"(?im)^\s*(?:private\s+)?axiom\b|@\[megatheorem|\b(?:sorry|admit|sorryAx)\b",source):
        return
    lines=source.splitlines()
    for i,line in enumerate(lines):
        if not re.match(r"^(?:theorem|lemma)\s+",line):
            continue
        end=i+1
        while end<len(lines) and (not lines[end].strip() or lines[end].startswith((" ","\t"))):
            end+=1
        block="\n".join(lines[i:end]).rstrip()
        if any(s in block for s in ["/-","-/","--","axiom","native_decide","unsafe","run_tac","exact?","by?","<|"]):
            continue
        if not 45<=len(block)<=900:
            continue
        m=re.search(r":=\s*by\b",block)
        if not m or ":=" in block[:m.start()]:
            continue
        prefix,proof=block[:m.end()],block[m.end():]
        if not 10<=len(proof.strip())<=380:
            continue
        canon=" ".join(proof.split())
        yield dict(module=name,blob=sha,line=i+1,prefix=prefix,proof=proof,
                   fingerprint=hashlib.sha256(canon.encode()).hexdigest())


def main():
    OUT.mkdir(exist_ok=True)
    seen=set()
    rows=[]
    n=0
    for name,source,sha in sources():
        n+=1
        for item in extract(name,source,sha):
            if item["fingerprint"] in seen:
                continue
            seen.add(item["fingerprint"])
            family=name.split("/")[0].split(".")[0]
            item["split"]="dev" if int(hashlib.sha256(family.encode()).hexdigest()[:8],16)%7==0 else "train"
            rows.append(item)
        if n%20==0:
            print("modules",n,"examples",len(rows))
    assert n==166
    raw="".join(json.dumps(row,ensure_ascii=False)+"\n" for row in rows).encode()
    (OUT/"proofs.jsonl").write_bytes(raw)
    report=dict(revision=REV,license="Apache-2.0",modules=n,examples=len(rows),
                split={k:sum(r["split"]==k for r in rows) for k in ("train","dev")},
                sha256=hashlib.sha256(raw).hexdigest())
    (OUT/"data.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    main()
