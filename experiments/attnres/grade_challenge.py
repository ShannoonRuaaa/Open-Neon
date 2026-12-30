"""Independent functional tests. Run generated solutions only inside Bubblewrap."""
import ast
import collections
import fnmatch
import itertools as it
import json
import math
import random
import re
import subprocess
import sys
from challenge import TASKS, ADVANCED


def cases():
    r=random.Random(94711)
    def ints(n): return [r.randrange(-6,7) for _ in range(n)]
    def word(n,alphabet="aabc"): return "".join(r.choice(alphabet) for _ in range(n))
    for i in range(48):
        n=i%10
        spans=[sorted(ints(2)) for _ in range(n)]
        covered=sorted(set(j for a,b in spans for j in range(a,b)))
        merged=[]
        for t in covered:
            if merged and merged[-1][1]==t:
                merged[-1][1]+=1
            else:
                merged.append([t,t+1])
        yield "intervals",[spans],merged
        yield "calendar",[spans],max((sum(a<=t<b for a,b in spans) for t in covered),default=0)
        xs=ints(n)
        k=r.randrange(-1,n+3)
        yield "rolling",[xs,k],[max(xs[j:j+k]) for j in range(n-k+1)] if 1<=k<=n else []
        k=r.randrange(1,15)
        yield "subarray",[xs,k],min((b-a for a in range(n) for b in range(a+1,n+1) if sum(xs[a:b])>=k),default=-1)
        a=[r.randrange(20) for _ in range(1+i%4)]
        b=a+[0,0] if i%3==0 else a[:-1]+[r.randrange(20)]
        v1,v2=(".".join(str(t).zfill(w) for t in p) for p,w in [(a,2),(b,1)])
        aa,bb=[p+[0]*(8-len(p)) for p in [a,b]]
        yield "versions",[v1,v2],(aa>bb)-(aa<bb)
        m=i%7+1
        edges=[[r.randrange(m),r.randrange(m),r.randrange(11)] for _ in range(i%17)]
        s,t=r.randrange(m),r.randrange(m)
        dist=[math.inf]*m
        dist[s]=0
        for _ in range(m):
            for u,v,w in edges:
                dist[v]=min(dist[v],dist[u]+w)
        yield "path",[m,edges,s,t],-1 if math.isinf(dist[t]) else dist[t]
        graph=[e[:2] for e in edges[:m]]
        if i%2:
            graph=[[min(a,b),max(a,b)] for a,b in graph if a!=b]
        if graph:
            graph.append(graph[0])
        order=next((list(p) for p in it.permutations(range(m)) if all(p.index(a)<p.index(b) for a,b in graph)),[])
        yield "order",[m,graph],order
        a=word(n,"ab.")
        p=word(r.randrange(8),"*??a.b") if i%3 else "*"+a[1:]
        yield "wild",[a,p],fnmatch.fnmatchcase(a,p)
        digits=word(n,"0011223679")
        def count(s):
            if not s: return 1
            if s[0]=="0": return 0
            return count(s[1:])+(count(s[2:]) if len(s)>1 and int(s[:2])<=26 else 0)
        yield "decode",[digits],count(digits) if digits else 0
        cols=r.randrange(7)
        grid=[[r.randrange(2) for _ in range(cols)] for _ in range(n)]
        yield "rotate",[grid],[[row[j] for row in reversed(grid)] for j in range(cols)] if n else []
        cells={(x,y) for x,row in enumerate(grid) for y,v in enumerate(row) if v}
        groups=0
        while cells:
            pending=[cells.pop()]
            groups+=1
            while pending:
                x,y=pending.pop()
                adjacent=cells.intersection([(x+1,y),(x-1,y),(x,y-1),(x,y+1)])
                cells-=adjacent
                pending.extend(adjacent)
        yield "islands",[grid],groups
        x,y=word(n),word(r.randrange(5))
        windows=(x[j:j+k] for k in range(n+1) for j in range(n-k+1))
        yield "substring",[x,y],next((w for w in windows if collections.Counter(w)>=collections.Counter(y)),"")
        dp=[[0]*(len(y)+1) for _ in range(n+1)]
        for j in range(n+1):
            for k in range(len(y)+1):
                dp[j][k]=j+k if not j*k else min(dp[j-1][k]+1,dp[j][k-1]+1,dp[j-1][k-1]+(x[j-1]!=y[k-1]))
        yield "edit",[x,y],dp[-1][-1]
        z=word(n+3,"()")
        lengths=[]
        for j in range(len(z)):
            balance=0
            for k in range(j,len(z)):
                balance+=1 if z[k]=="(" else -1
                if balance<0: break
                if not balance: lengths.append(k-j+1)
        yield "brackets",[z],max(lengths,default=0)
        cap=i%5
        ops=[]
        cache={}
        out=[]
        for j in range(32):
            key=r.randrange(6)
            if r.randrange(2):
                ops.append(["get",key])
                out.append(cache.get(key,-1))
                if key in cache: cache[key]=cache.pop(key)
            else:
                v=r.randrange(13)
                ops.append(["put",key,v])
                cache.pop(key,None)
                cache[key]=v
                if len(cache)>cap: cache.pop(next(iter(cache)))
        yield "cache",[cap,ops],out
        items=[[r.randrange(6),r.randrange(9)] for _ in range(n)]
        budget=r.randrange(14)
        yield "knapsack",[items,budget],max(sum(v for _,v in subset) for size in range(n+1)
            for subset in it.combinations(items,size) if sum(w for w,_ in subset)<=budget)
    yield "subarray",[[2,-1,2],3],3
    yield "wild",["[","["],True
    yield "wild",["a","[ab]"],False
    yield "substring",["ADOBECODEBANC","ABC"],"BANC"
    yield "decode",["100"],0
    yield "decode",["101"],1
    yield "brackets",[""],0
    yield "knapsack",[[[0,5],[0,6],[1,8]],0],11
    yield "path",[3,[[0,1,8],[0,1,2],[1,2,0],[0,2,5]],0,2],2


def advanced_cases():
    rng=random.Random(6724)
    for i in range(48):
        n=i%8+1
        edges=[[a,b] for a,b in it.combinations(range(n),2) if rng.random()<.32]
        def components(skip):
            labels=list(range(n))
            for a,b in edges:
                if skip not in (a,b):
                    labels=[labels[a] if x==labels[b] else x for x in labels]
            return len({labels[j] for j in range(n) if j!=skip})
        base=components(None)
        yield "cuts",[n,edges],[j for j in range(n) if components(j)>base]
        m=rng.randrange(1,7)
        g=[[rng.randrange(2) for _ in range(m)] for _ in range(n)]
        area=0
        for x,y in it.combinations(range(n+1),2):
            for a,b in it.combinations(range(m+1),2):
                if all(all(row[a:b]) for row in g[x:y]):
                    area=max(area,(y-x)*(b-a))
        yield "rectangle",[g],area
        # Preserve the rectangle fixture when opening the walk endpoints.
        g=[row[:] for row in g]
        g[0][0]=g[-1][-1]=0
        k=i%4
        # Bellman updates over position and obstacles used.
        dp={(0,0,0):0}
        for _ in range(n*m):
            old=dp.copy()
            for (x,y,z),d in old.items():
                for a,b in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)):
                    if 0<=a<n and 0<=b<m and z+g[a][b]<=k:
                        p=(a,b,z+g[a][b])
                        dp[p]=min(dp.get(p,math.inf),d+1)
            if old==dp: break
        yield "walk",[g,k],min((v for (a,b,_),v in dp.items() if a==n-1 and b==m-1),default=-1)
        jobs=[rng.sample(range(10),2) for _ in range(i%10)]
        jobs=[sorted(pair)+[rng.randrange(-5,17)] for pair in jobs]
        subsets=(sorted(p) for size in range(len(jobs)+1) for p in it.combinations(jobs,size))
        yield "schedule",[jobs],max(sum(t[2] for t in seq) for seq in subsets if all(a[1]<=b[0] for a,b in zip(seq,seq[1:])))
        jumps=[rng.randrange(4) for _ in range(n)]
        dist=[0]+[math.inf]*(n-1)
        for j in range(n):
            for t in range(j+1,min(n,j+1+jumps[j])):
                dist[t]=min(dist[t],dist[j]+1)
        yield "cycle",[jumps],-1 if math.isinf(dist[-1]) else dist[-1]
        nums=[rng.randrange(-9,10) for _ in range(n)]
        k=rng.randrange(1,n+1)
        partitions=((0,*p,n) for p in it.combinations(range(1,n),k-1))
        yield "split",[nums,k],min(max(sum(nums[a:b]) for a,b in zip(p,p[1:])) for p in partitions)
    yield "rectangle",[[]],0


RUNNER = """
import json,sys
source,name,inputs=json.load(sys.stdin)
ns={}
exec(source,ns)
fn=ns[name]
for args in inputs:
    try: print(json.dumps(fn(*args),allow_nan=False))
    except Exception as exc: print(json.dumps(type(exc).__name__))
"""
CMD=["bwrap","--unshare-all","--die-with-parent","--new-session","--clearenv","--ro-bind","/usr","/usr",
     "--symlink","usr/lib","/lib","--symlink","usr/lib64","/lib64","--dev","/dev","--tmpfs","/tmp",
     "--chdir","/tmp","/usr/bin/prlimit","--cpu=2","--as=201326592","--fsize=0","--nofile=48",
     "--core=0","--nproc=0","/usr/bin/python3","-I","-S","-B","-c",RUNNER]


def execute(source,name,inputs):
    result=subprocess.run(CMD,input=json.dumps([source,name,inputs]),capture_output=True,text=True,timeout=5)
    if result.returncode:
        raise ValueError(result.stderr[-180:])
    return [json.loads(line) for line in result.stdout.splitlines()]


def grade(row,tests):
    key=row["key"]
    text=row["text"].strip()
    if row["task"]=="explain":
        answer=re.search(r"(?im)^\s*answer:\s*([0-9,]+)\s*\.?\s*\Z",text.replace("*",""))
        return dict(passed=bool(answer and answer[1].replace(",","")==str(row["answer"])),
                    extracted=answer[1] if answer else None)
    if row["task"]!="code":
        return dict(passed=text==str(row["answer"]))
    match=re.fullmatch(r"[\x60]{3}(?:python3?|py)?\s*(.*?)\s*[\x60]{3}",text,re.S|re.I)
    source=match.group(1) if match else text
    name=(TASKS|ADVANCED)[key].split("(")[0]
    inputs,expected=zip(*tests[key])
    try:
        tree=ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node,(ast.Import,ast.ImportFrom)):
                mods=[node.module] if isinstance(node,ast.ImportFrom) else [a.name for a in node.names]
                if any(m not in {"collections","heapq","itertools","math","functools","re","typing","bisect","operator","string","fnmatch","sys"} for m in mods):
                    raise ValueError("unsupported import")
            if isinstance(node,ast.Attribute) and node.attr.startswith("__"):
                raise ValueError("unsupported attribute")
            if isinstance(node,ast.Name) and node.id in {"open","eval","exec","compile","__import__","globals","locals","getattr","setattr","input"}:
                raise ValueError("unsupported builtin")
        results=execute(source,name,inputs)
        if len(results)!=len(expected): raise ValueError("output count")
        failures=[i for i,(a,b) in enumerate(zip(results,expected)) if a!=b or type(a)!=type(b)]
        return dict(passed=not failures,tests=len(expected),failures=failures)
    except (SyntaxError,ValueError,subprocess.TimeoutExpired) as e:
        return dict(passed=False,error=str(e)[:200])


if __name__=="__main__":
    assert execute("def demo(x): return x*x","demo",[[7]])==[49]
    tests=collections.defaultdict(list)
    for key,args,answer in it.chain(cases(),advanced_cases()):
        tests[key].append((args,answer))
    for row in map(json.loads,open(sys.argv[1])):
        print(json.dumps({k:row[k] for k in ["model","task","key"]}|grade(row,tests)))
