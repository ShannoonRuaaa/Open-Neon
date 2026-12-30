"""Prospective test set. No dependency on model predictions."""
from collections import Counter
import ctypes as C
import hashlib
from itertools import combinations, product, permutations
import json
from math import comb, gcd, lcm
from pathlib import Path
import random
import re

from qwen_tasks import template
from confirm_code import programs

OUT=Path(".local/experiment/confirm_open01")


def reasoning(rng):
    for i in range(3):
        m,n=rng.sample(range(4,10),2)
        a,b=sorted((rng.randrange(2,6),rng.randrange(7,11)))
        y=sum(comb(m,j)*comb(n,a-j) for j in range(1,min(m,a-1)+1) if j%2==1)
        z=sum(0<sum(c)<a and sum(c)%2==1 for c in combinations([1]*m+[0]*n,a))
        yield "teams",f"There are {m} artists and {n} writers, all distinct. How many unordered teams of {a} have both occupations represented and an odd number of artists?",y,z

        n=rng.randrange(18,40)
        k=rng.randrange(3,8)
        y=sum((n-t)//k+1 for t in range(0,n+1,2))
        z=sum(x+2*u+k*v==n for x,u,v in product(range(n+1),repeat=3))
        yield "coins",f"How many triples of nonnegative integers (x,u,v) solve x + 2u + {k}v = {n}?",y,z

        n=rng.randrange(36,88)
        a,b=rng.sample(range(3,12),2)
        y=sum((t%a==0) != (t%b==0) for t in range(1,n+1))
        z=n//a+n//b-2*(n//lcm(a,b))
        yield "lamps",f"Lights numbered 1 to {n} are off. Toggle all multiples of {a}, then toggle all multiples of {b}. How many lights are on?",y,z

        n=rng.randrange(5,9)
        r=rng.randrange(2,n)
        y=sum(all(abs(i-j)!=1 for i,j in zip(p,p[1:])) and p.index(r)<p.index(1) for p in permutations(range(1,n+1)))
        def count(prefix,left):
            if not left:
                return 1
            return sum(count(prefix+[x],left-{x}) for x in left
                       if (not prefix or abs(x-prefix[-1])>1) and (x!=1 or r not in left))
        yield "shelf",f"Books 1 through {n} are each placed once on a shelf. Consecutive numbers may not be adjacent in either order. Book {r} must be left of book 1. How many orders are allowed?",y,count([],set(range(1,n+1)))

        a,b=rng.sample(range(4,13),2)
        n=rng.randint(35,75)
        y=sum(gcd(t,a*b)==1 for t in range(1,n+1))
        z=sum(all(not (t%d==a*b%d==0) for d in range(2,min(t,a*b)+1)) for t in range(1,n+1))
        yield "coprime",f"How many integers from 1 through {n} share no prime factor with either {a} or {b}?",y,z

        distances=sorted(rng.sample(range(2,24),5))
        a,b,c,d,e=distances
        # Enumerate all feasible crossings with the torch on either bank.
        costs={(0,0):0}
        for _ in range(32):
            old=costs.copy()
            for (mask,side),val in old.items():
                for k in (1,2):
                    for group in combinations([j for j in range(5) if mask>>j&1==side],k):
                        key=mask^sum(1<<j for j in group),1-side
                        costs[key]=min(costs.get(key,100000),val+max(distances[j] for j in group))
            if costs==old:
                break
        y=min(a+2*b+e,2*a+d+e)+a+b+c
        yield "torch",f"Five hikers take {distances} minutes respectively to cross a bridge. They start together on one side with one torch. One or two cross at a time and must carry it, at the slower hiker's pace. What is the minimum total time in minutes for all to cross?",y,costs[31,1]

        a,b,c=rng.sample(range(2,8),3)
        t=rng.randint(7,13)
        y=sum(1 for x in range(1,a+1) for u in range(1,b+1) if 1<=t-x-u<=c)
        z=sum((-1)**len(s)*comb(t-sum(s)-1,2) for k in range(4) for s in combinations([a,b,c],k) if t-sum(s)>=3)
        yield "spinners",f"Three labeled spinners have sectors 1..{a}, 1..{b}, and 1..{c} respectively. How many ordered outcomes total exactly {t}?",y,z

        a,b=rng.sample(range(3,10),2)
        x=rng.randint(6,14)
        n=rng.randint(4,8)
        y=x
        for j in range(1,n+1):
            y=2*y+a if j%2 else y-b
        z=2**((n+1)//2)*x+sum((a if j%2 else -b)*2**((n+1)//2-(j+1)//2) for j in range(1,n+1))
        yield "machine",f"A machine starts at {x}. On odd-numbered steps it doubles the current value then adds {a}. On even steps it subtracts {b}. What value remains after step {n}?",y,z


def context(rng,lib,buf):
    # Generate a separate document for every question. Recompute the
    # answer from the serialized document before accepting it.
    for n in (2100,3450):
        for rep in range(2):
            for kind in ("release","relay","median","duration","consensus","roster"):
                keys=rng.sample(range(300,999),5)
                a,b,c,d,e=keys
                v=rng.sample(range(10,90),5)
                x,y,z,u,w=v
                if kind=="release":
                    facts=[f"Module {a} build {j} {status} port {port}" for j,status,port in
                           [(14,"approved",x),(23,"withdrawn",y),(20,"approved",z),(18,"approved",w)]]
                    ask=f"Which port belongs to the highest numbered approved build of module {a}?"
                    ans=z
                elif kind=="relay":
                    facts=[f"Node {a} forwards to {b}",f"Node {b} forwards to {c}",f"Node {c} forwards to {d}",f"Node {d} forwards to {e}"]
                    ask=f"Starting at node {a}, which node do you reach after exactly three forwards?"
                    ans=d
                elif kind=="median":
                    facts=[f"Probe {a} sample {j} reads {v[j]}" for j in range(5)]
                    ask=f"What is the median reading of the five samples of probe {a}?"
                    ans=sorted(v)[2]
                elif kind=="duration":
                    facts=[f"Engine {a} starts at minute {x}",f"Engine {a} stops at minute {y+100}",
                           f"Engine {a} starts at minute {200+z}",f"Engine {a} stops at minute {300+u}"]
                    ask=f"How many total minutes did engine {a} run? Sum the elapsed durations of both runs."
                    ans=200+y+u-x-z
                elif kind=="consensus":
                    facts=[f"Panel {a} voter {j} chose {p}" for j,p in enumerate([x,y,z,x,x])]
                    ask=f"Which number received a majority of the five votes of panel {a}?"
                    ans=x
                else:
                    facts=[f"Class {a} entry {j} seat {p}" for j,p in enumerate([x,y,x,z,u])]
                    ask=f"Which seat number occurs twice in the five entries for class {a}?"
                    ans=x
                rng.shuffle(facts)
                filler=[]
                for j in range(300):
                    i=rng.randint(100,299)
                    p,q,r=rng.sample(range(10,99),3)
                    filler.append(rng.choice([f"Module {i} build {p} approved port {q}",
                          f"Node {i} forwards to {rng.randrange(100,300)}",f"Probe {i} sample {q} reads {r}",
                          f"Engine {i} starts at minute {r}",f"Panel {i} voter {p} chose {q}",
                          f"Class {i} entry {p} seat {r}"]))
                def build(size):
                    lines=filler[:size]
                    for j,line in reversed(list(enumerate(facts))):
                        lines.insert(int(size*(.06+.87*j/(len(facts)-1))),line)
                    return "Read these independent log entries. Their order is arbitrary.\n"+"\n".join(lines)+"\n"+ask+SUFFIX
                lo,hi=0,len(filler)
                while lo<hi:
                    mid=(lo+hi+1)//2
                    if 0<lib.encode(template(build(mid)).encode(),buf,4096)<=n:
                        lo=mid
                    else:
                        hi=mid-1
                prompt=build(lo)
                lines=[s for s in prompt.splitlines()[1:-1] if s.split()[1] in set(map(str,keys))]
                assert sorted(lines)==sorted(facts)
                vals=[int(s.split()[-1]) for s in lines]
                if kind=="release":
                    check=max((int(s.split()[3]),int(s.split()[-1])) for s in lines if "approved" in s)[1]
                elif kind=="relay":
                    links={int(s.split()[1]):int(s.split()[-1]) for s in lines}
                    check=links[links[links[a]]]
                elif kind=="duration":
                    check=sum(t if "stops" in s else -t for s,t in zip(lines,vals))
                elif kind=="median":
                    check=next(t for t in vals if sum(q<t for q in vals)==2)
                else:
                    check=Counter(vals).most_common(1)[0][0]
                assert ans==check
                yield f"{n}-{rep}-{kind}",prompt,ans


SUFFIX=" Give a brief calculation or justification. End with a separate line 'Answer: N' where N is the final integer."


def main():
    OUT.mkdir(exist_ok=True)
    rng=random.Random(740411)
    lib=C.CDLL(".local/experiment/qwen_vocab.so")
    buf=(C.c_int*4096)()
    assert lib.load_vocab(b".local/models/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf")==262144
    rows=[]
    def add(task,key,prompt,answer):
        n=lib.encode(template(prompt).encode(),buf,4096)
        assert 0<n<4096,(key,n)
        if task=="long":
            assert n>=int(key.split("-")[0])-25
        rows.append(dict(task=task,key=key,prompt=prompt,answer=answer,limit=None,
                         prompt_tokens=n,sha256=hashlib.sha256(prompt.encode()).hexdigest()))
    for i,(key,p,y,z) in enumerate(reasoning(rng)):
        assert y==z,(key,p,y,z)
        add("reason",f"{i}-{key}",p+SUFFIX,y)
    tests={}
    for name,description,cases in programs(rng):
        add("code",name,"Write a Python 3 function "+description+" Return Python code only. Standard library only. No examples or input/output.",None)
        tests[name]=cases
    for k,p,y in context(rng,lib,buf):
        add("long",k,p,y)
    assert len(rows)==len({r["sha256"] for r in rows})==64
    prior=json.loads(Path(".local/experiment/qwen4/tasks.json").read_bytes())
    assert not {r["prompt"] for r in prior}&{r["prompt"] for r in rows}
    for name,data in [("tasks",rows),("tests",tests)]:
        path=OUT/(name+".json")
        raw=json.dumps(data,sort_keys=True).encode()
        if path.exists() and path.read_bytes()!=raw:
            raise ValueError("manifest changed")
        path.write_bytes(raw)
        print(name,len(data),hashlib.sha256(raw).hexdigest())


if __name__=="__main__":
    main()
