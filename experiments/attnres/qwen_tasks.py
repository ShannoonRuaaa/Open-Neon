"""Rebuild challenge prompts with Gemma's tokenizer. Verify all six archived arms."""
import ctypes as C
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import challenge as t

ROOT=Path(".local/experiment")
OUT=ROOT/"qwen4"
ARMS=("gemma","baseline","candidate","trained25","adaptive","supervised")


def template(q):
    return f"<|turn>user\n{q}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"


def main():
    OUT.mkdir(exist_ok=True)
    t.c=SimpleNamespace(template=template)
    t.lib=C.CDLL(str(ROOT/"qwen_vocab.so"))
    t.buf=(C.c_int*4096)()
    if t.lib.load_vocab(b".local/models/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf")!=262144:
        raise RuntimeError("vocabulary")
    first,second=list(t.suite()),list(t.suite(True))
    suites=[first,second,list(t.paired_lengths())]
    for subset in ({"walk","5-ordering","6-elimination"},{"decode","9-game"}):
        suites.append([(k,key,p,a,1024) for k,key,p,a,_ in first+second
                       if k in ("code","explain") and key in subset])
    rows=[]
    for run,suite in enumerate(suites,1):
        for task,key,prompt,answer,limit in suite:
            n=t.lib.encode(template(prompt).encode(),t.buf,4096)
            assert n>0 and n+limit<=4096
            rows.append(dict(run=run,task=task,key=key,prompt=prompt,answer=answer,
                             limit=limit,prompt_tokens=n,sha256=hashlib.sha256(prompt.encode()).hexdigest()))
    assert len(rows)==94
    for arm in ARMS:
        refs=list(map(json.loads,(ROOT/f"answer15/challenge/{arm}.jsonl").read_text().splitlines()))
        assert len(refs)==len(rows)
        for ref,row in zip(refs,rows):
            assert all(ref[k]==row[k] for k in ("run","task","key","answer","prompt_tokens")),row["key"]
    raw=json.dumps(rows,sort_keys=True).encode()
    (OUT/"tasks.json").write_bytes(raw)
    print("verified",len(rows),len(ARMS),hashlib.sha256(raw).hexdigest())


if __name__=="__main__":
    main()
