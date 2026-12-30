"""Generate and verify independent trial 02 before any inference."""
import ctypes as C
import hashlib
import json
from pathlib import Path
import random
from qwen_tasks import template
from frontier_reason import questions
from frontier_code import tasks
from frontier_docs import documents

OUT=Path(".local/experiment/frontier02")


def generate():
    OUT.mkdir(exist_ok=True)
    lib=C.CDLL(".local/experiment/qwen_vocab.so")
    assert lib.load_vocab(b".local/models/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf")==262144
    buf=(C.c_int*16384)()
    def encode(prompt):
        return lib.encode(template(prompt).encode(),buf,16384)
    rows=[]
    tests={}
    def add(task,key,prompt,answer):
        n=encode(prompt)
        assert 0<n<16384
        rows.append(dict(task=task,key=key,prompt=prompt,answer=answer,limit=None,
                         sha256=hashlib.sha256(prompt.encode()).hexdigest(),prompt_tokens=n))
    for i,(name,p,y,z) in enumerate(questions(random.Random(842100))):
        assert y==z,(p,y,z)
        add("reason",f"{i}-{name}",p+" Give a concise justification and finish on a separate line 'Answer: N' where N is the final integer.",y)
    for key,desc,cases in tasks(random.Random(842101)):
        add("code",key,"Implement this Python 3 function. "+desc+" Use only the standard library. Return one complete implementation in a single Python code block, with no examples, input/output or commentary.",None)
        tests[key]=cases
    for key,p,y in documents(random.Random(842102),encode):
        add("long",key,p,y)
    assert len(rows)==len({v["sha256"] for v in rows})==60
    assert len(tests)==18
    old=set()
    for folder in ("qwen4","confirm_open01"):
        old.update(v["sha256"] for v in json.loads((OUT.parent/folder/"tasks.json").read_bytes()))
    assert not old&{v["sha256"] for v in rows}
    for folder in ("answer15","adaptive15"):
        previous=json.loads((OUT.parent/folder/"manifest.json").read_bytes())
        if folder=="answer15":
            ids={tuple(v[3]) for v in previous}
            for v in rows:
                n=encode(v["prompt"])
                assert tuple(buf[:n]) not in ids
        else:
            hashes={v[2] for v in previous}
            for v in rows:
                assert hashlib.sha256(" ".join(v["prompt"].casefold().split()).encode()).hexdigest() not in hashes
    print("tests",sum(map(len,tests.values())))
    for key,data in [("tasks",rows),("tests",tests)]:
        path=OUT/(key+".json")
        raw=json.dumps(data,sort_keys=True).encode()
        if path.exists() and raw!=path.read_bytes():
            raise RuntimeError("manifest changed")
        path.write_bytes(raw)
        print(key,len(data),hashlib.sha256(raw).hexdigest())


if __name__=="__main__":
    generate()
