"""Frozen native traces at the assistant boundary for exact one-token answers."""
import random
import hashlib
import json
import ctypes as C
import torch
from adaptive_collect import lib, c, trace, capture, ROOT

OUT=ROOT/"answer15"
MODEL=b".local/models/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf"


def examples():
    rng=random.Random(740151)
    seen=set()
    train,valid=[],[]
    for kind,count in [("reason",8000),("python",6000),("records",6000)]:
        group=[]
        while len(group)<count+64:
            a,b,d=rng.sample(range(11,100),3)
            v=rng.sample(range(10),8)
            i=rng.randrange(8)
            if kind=="reason":
                p,y=rng.choice([
                    (f"Last digit of {a} times {b} plus {d}?",(a*b+d)%10),
                    (f"Remainder of {a}+{b} divided by {v[0]+1}?",(a+b)%(v[0]+1)),
                    (f"How many multiples of {a} lie in [{b}, {b+3*a+d%a}]?",
                     (b+3*a+d%a)//a-(b-1)//a),
                    (f"Starting at {a}, add {b} exactly {d} times. Units digit?",(a+b*d)%10),
                    (f"Which position contains {v[i]} in {v}? Count from 1.",i+1)])
            elif kind=="python":
                expr,y=rng.choice([(f"{v}[{i}]",v[i]),(f"{v}.index({v[i]})",i),
                                   (f"({a} ^ {b} ^ {d}) % 10",(a^b^d)%10),
                                   (f"sum({v}[:{i+1}]) % 10",sum(v[:i+1])%10),
                                   (f"sorted({v})[{i}]",sorted(v)[i])])
                p=f"Python output of print({expr})?"
            else:
                ids=rng.sample(range(10,100),8)
                lines=[f"{k}={t}" for k,t in zip(ids,v)]
                y=v[i]
                if rng.randrange(2):
                    lines.insert(rng.randrange(i+1),f"{ids[i]}={(y+1)%10}")
                p=" ".join(lines)+f". Latest value of key {ids[i]}?"
            p+=" Reply with one digit only."
            if p in seen:
                continue
            seen.add(p)
            assert 0<=y<=9
            group.append((kind,p,y))
        valid.extend(group[:64])
        train.extend(group[64:])
    rng.shuffle(train)
    rng.shuffle(valid)
    return valid+train


def collect():
    OUT.mkdir(exist_ok=True)
    if (OUT/"supervised.pt").exists():
        raise RuntimeError("already trained")
    rows=[]
    for kind,p,y in examples():
        prefix=c.template(p)
        ids=c.encode(prefix)
        full=c.encode(prefix+str(y))
        assert full[:-1]==ids
        rows.append((kind,y,full[-1],ids))
    assert len(set(r[2] for r in rows))==10 and len(set(tuple(r[3]) for r in rows))==20192
    manifest=json.dumps(rows).encode()
    path=OUT/"manifest.json"
    if path.exists() and path.read_bytes()!=manifest:
        raise ValueError("manifest mismatch")
    path.write_bytes(manifest)
    print(hashlib.sha256(manifest).hexdigest(),max(len(r[3]) for r in rows))
    lib.teacher_sequences(12)
    if not lib.configure(capture):
        raise RuntimeError("configure")
    lib.answer_logits.restype=c.fp
    for offset in range(0,len(rows),32):
        path=OUT/f"batch{offset:05d}.pt"
        if path.exists():
            continue
        blocks=[]
        left=rows[offset:offset+32]
        while left:
            block=[]
            while left and len(block)<12 and sum(len(r[3]) for r in block)+len(left[0][3])<=128:
                block.append(left.pop(0))
            blocks.append(trace(block))
            if offset==0 and len(blocks)==1:
                logits=torch.from_numpy(c.np.ctypeslib.as_array(lib.answer_logits(),shape=(len(block),262144))).clone()
                torch.save(logits,OUT/"reference.pt")
        x=torch.cat(blocks,1).bfloat16()
        assert x.shape==(61,32,2816) and x.isfinite().all()
        torch.save(x,path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        if offset%320==0 or offset+32==len(rows):
            print(offset+32)


if __name__=="__main__":
    c.vocab=lib.load_model(MODEL,b".local/runtime/llama-b13810")
    if c.vocab!=262144:
        raise RuntimeError("model")
    try:
        collect()
    finally:
        lib.shutdown_model()
