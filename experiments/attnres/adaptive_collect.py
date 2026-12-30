"""Collect one full-depth frozen teacher sample per independent prompt."""
import ctypes as C
from collections import Counter
import hashlib
import json
import random
import sys
import time
import traceback

import torch
import numpy as np
import compare as c
from progressive import DATA, ROOT
from train import TRAIN, VALID, FRESH
from challenge import reasoning, TASKS, ADVANCED

OUT = ROOT / "adaptive15"
lib = c.lib
lib.teacher_sequences.restype = None
lib.teacher_batch.restype = C.c_int


def dataset():
    rng = random.Random(150740)
    raw = (ROOT/"dolly.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=DATA:
        raise RuntimeError("Dolly hash mismatch")
    seen = {" ".join(q.casefold().split()) for q in (
        TRAIN+VALID+[p for p,_ in c.CASES+FRESH]+[p for _,p,_ in reasoning()]
        +list(TASKS.values())+list(ADVANCED.values()))}
    rows=list(enumerate(map(json.loads,raw.splitlines())))
    rng.shuffle(rows)
    def generated(kind):
        for i in range(12000):
            a,b,d=rng.sample(range(3,90),3)
            w="".join(rng.sample("abcdefghijklmnopqrstuvw",6))
            if kind=="math":
                text=[f"Compute {a} * {b} minus {d}.", f"Find gcd({a},{b}) plus {d}.",
                      f"Reduce the ratio {a*b}:{b*d}.",f"Count multiples of {a} from {b} through {d+100}.",
                      f"Solve {a}x + {b} = {a*d+b}.",f"Choose {d%4+1} of {a+5} objects. How many ways?",
                      f"An item costs {a+b}. Apply a {d}% discount.",f"Smallest common multiple of {a}, {b}, {d}?"][i%8]
            elif kind=="python":
                text="Python result: "+[
                    f"'{w}'[::-2]",f"sum(range({a},{a+b},{d%6+1}))",f"divmod({a*b},{d})",
                    f"sorted(set('{w+w[:2]}'))",f"'{w}'.replace('{w[1]}','{w[4]}')",
                    f"[x%{d} for x in ({a},{b})]",f"max([{a},{b},{d}],key=str)",
                    f"'{w}'.find('{w[3:5]}')"][i%8]
            else:
                text=[f"{w}: {a} sold, {b} returned. Net sales?",
                      f"Route {w} to {w[:2]}. {w[:2]} uses dock {d}. Which dock?",
                      f"Stock {w} starts at {a+b}. Ship {b}, add {d}. Final stock?",
                      f"Ref {w} was {a}, changed to {b}. Latest value?",
                      f"Team {w} scored {a}, {b}, {d}. Median?",
                      f"{w[:3]} has {a} and {w[3:]} has {b}. Who has more?",
                      f"Bin {w} holds {a*b}. Each box holds {b}. Box count?",
                      f"Project {w} took {a}h and {b}min. Total minutes?"][i%8]
            yield i,text
    training,valid=[],[]
    for kind,total,hold in (("dolly",8000,32),("math",4000,32),("python",4000,32),("records",4000,32)):
        stream=(((i,r["instruction"].strip()) for i,r in rows if not r["context"].strip()
                  and 14<=len(r["instruction"].strip())<=170) if kind=="dolly" else generated(kind))
        group=[]
        for idx,p in stream:
            norm=" ".join(p.casefold().split())
            if norm in seen or "<|" in p or "\0" in p:
                continue
            seen.add(norm)
            # Alternate final content token and assistant generation boundary.
            prompt=c.template(p) if rng.randrange(2) else "<|turn>user\n"+p
            try:
                ids=c.encode(prompt)
            except ValueError:
                continue
            if len(ids)>56:
                continue
            group.append((kind,idx,hashlib.sha256(norm.encode()).hexdigest(),ids))
            if len(group)==total+hold:
                break
        if len(group)!=total+hold:
            raise ValueError((kind,len(group)))
        training.extend(group[:total])
        valid.extend(group[total:])
    rng.shuffle(training)
    rng.shuffle(valid)
    return valid+training


@c.callback
def capture(name, ptr, size):
    try:
        name=name.decode()
        if name=="inp_scaled" or name.startswith(("attn_post_norm-", "ffn_post_norm-")):
            step=len(states)
            expected="inp_scaled" if not step else ("attn_post_norm-" if step%2 else "ffn_post_norm-")+str((step-1)//2)
            if name!=expected:
                raise ValueError((name, expected))
            x=np.ctypeslib.as_array(ptr,shape=(size,2816))
            if size==len(ends):
                values=x.copy()
            elif size==ends[-1]+1:
                values=x[ends]
            else:
                raise ValueError((name,size,ends))
            states.append(torch.from_numpy(values))
        return 0
    except Exception:
        c.errors.append(traceback.format_exc())
        return -1


def trace(records):
    global ends,states
    states=[]
    sizes=[len(r[3]) for r in records]
    ends=np.cumsum(sizes)-1
    ids=[j for row in records for j in row[3]]
    rc=lib.teacher_batch((C.c_int*len(ids))(*ids),(C.c_int*len(sizes))(*sizes),len(sizes))
    if c.errors or rc or len(states)!=61:
        raise RuntimeError((rc,len(states),c.errors))
    return torch.stack(states,0)


def collect():
    OUT.mkdir(exist_ok=True)
    rows=dataset()
    meta=[(k,i,h,len(ids)) for k,i,h,ids in rows]
    manifest=json.dumps(meta).encode()
    path=OUT/"manifest.json"
    if path.exists() and path.read_bytes()!=manifest:
        raise RuntimeError("manifest mismatch")
    path.write_bytes(manifest)
    print(len(rows),Counter(r[0] for r in rows[128:]),sum(x[-1] for x in meta),hashlib.sha256(manifest).hexdigest())
    lib.teacher_sequences(12)
    if not lib.configure(capture):
        raise RuntimeError("context failed")
    pair=trace(rows[:2])
    singles=torch.cat([trace([r]) for r in rows[:2]],1)
    alignment=torch.nn.functional.cosine_similarity(pair,singles,dim=-1)
    print("cosine",alignment[0].tolist(),alignment.median().item(),alignment[-1].tolist())
    if alignment[0].min()<.999 or alignment.median()<.95:
        raise RuntimeError("batch/sequence mismatch")
    start=time.monotonic()
    for offset in range(0,len(rows),32):
        path=OUT/f"batch{offset:05d}.pt"
        if path.exists():
            continue
        blocks=[]
        group=[]
        for row in rows[offset:offset+32]:
            if len(group)==12 or sum(len(r[3]) for r in group)+len(row[3])>128:
                blocks.append(trace(group))
                group=[]
            group.append(row)
        blocks.append(trace(group))
        result=torch.cat(blocks,dim=1).to(torch.bfloat16)
        if result.shape!=(61,32,2816) or not torch.isfinite(result).all():
            raise RuntimeError("bad activation")
        torch.save(result,path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        if offset%320==0 or offset+32==len(rows):
            print(offset+32,round(time.monotonic()-start,2))


if __name__=="__main__":
    c.vocab=lib.load_model(b".local/models/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf",b".local/runtime/llama-b13810")
    if c.vocab!=262144:
        raise RuntimeError("model load failure")
    try:
        collect()
    finally:
        lib.shutdown_model()
