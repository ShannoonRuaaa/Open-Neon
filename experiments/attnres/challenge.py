"""Deterministic matched challenge. Inference never executes model text."""
import itertools as it
import json
import math
import random
import sys
from pathlib import Path

TASKS = {
    "intervals": "merge(spans): Merge overlapping or touching half-open integer intervals. Discard empty intervals. Return sorted pairs. Input may be unsorted and nested.",
    "rolling": "maxima(xs,k): Return the maximum of each contiguous window of size k in order. Return [] for invalid k. Use linear time.",
    "subarray": "shortest(xs,k): Return the length of the shortest nonempty contiguous subarray with sum at least k, else -1. Negative elements allowed. k is positive. Use linear time.",
    "versions": "compare(a,b): Compare dotted nonnegative integer version strings numerically, ignoring leading zeros and missing trailing zeros. Return -1, 0, or 1 for a less than, equal to, or greater than b.",
    "path": "cost(n,edges,s,t): Return the minimum cost of a directed path from s to t, or -1 if unreachable. Nodes 0 to n-1. Each edge is [u,v,nonnegative weight]. Parallel edges allowed.",
    "order": "order(n,edges): Return the lexicographically smallest topological ordering of nodes 0 to n-1 or [] if cyclic. Each [u,v] requires u before v. Repeated edges are allowed.",
    "wild": "match(text,pattern): Full string wildcard matching. ? matches one character, * matches any sequence including empty. Every other character is literal. Avoid exponential runtime.",
    "decode": "decode(s): Count the ways to split a digit string into numbers 1 to 26 inclusive with no leading zeros. Empty input has zero ways.",
    "rotate": "rotate(matrix): Return a rectangular matrix rotated 90 degrees clockwise as lists of lists. Return [] for zero rows or columns.",
    "islands": "islands(grid): Count four-neighbor connected components of integer ones in a rectangular binary matrix. Empty input is allowed.",
    "substring": "cover(s,t): Return the shortest substring of s containing all characters of t including duplicates. Break ties by earliest start. Return an empty string if impossible or t is empty.",
    "calendar": "rooms(events): Return the minimum rooms for [start,end) meetings. Input is unsorted, times can be negative. Empty meetings do not require rooms.",
    "edit": "distance(a,b): Return the Levenshtein edit distance between strings a and b with unit insertion, deletion, substitution. Use O(min(len(a),len(b))) auxiliary memory.",
    "brackets": "longest(s): For a string of parentheses return the length of its longest contiguous balanced substring. Return 0 if none.",
    "cache": "cache(cap,ops): Implement an LRU cache. Operations are ['put',key,value] and ['get',key]. Both successful reads and writes refresh recency. Return the list of get results, using -1 for misses. Capacity can be zero.",
    "knapsack": "best(items,budget): Each [cost,value] pair may be taken at most once. Return maximum total value at total cost <= budget. Nonnegative integers, zero-cost items allowed.",
}


def reasoning():
    rng = random.Random(816230)
    for rep in range(3):
        n = 9+rep
        yield "seating", f"Seat {n} distinct people in a row. Ana and Bo must be adjacent, but Cy and Di must not be adjacent. How many orders?", 2*math.factorial(n-1)-4*math.factorial(n-2)
        a,b = [(7,11),(8,13),(9,14)][rep]
        start=230+rep*48
        yield "remainder", f"Find the least integer greater than {start} that leaves remainder 3 when divided by {a} and remainder 5 when divided by {b}.",next(i for i in it.count(start+1) if i%a==3 and i%b==5)
        n=5+rep
        yield "routes",f"From (0,0) to ({n},{n+1}) taking only unit steps right or up, how many paths avoid (2,3)?",math.comb(2*n+1,n)-10*math.comb(2*n-4,n-2)
        nums = rng.sample(range(2,26),8)
        yield "selection", f"From {nums} select exactly three entries, no two consecutive in the original list. What is the greatest possible sum?",max(sum(nums[i] for i in c) for c in it.combinations(range(8),3) if c[0]+1<c[1] and c[1]+1<c[2])
        k=3+rep
        yield "distribution",f"How many ways can {k*3} identical coins be divided among four distinct children, each receiving at least one and at most {k}?",sum(sum(c)==3*k for c in it.product(range(1,k+1),repeat=4))
        order=list("ABCDEF")
        rng.shuffle(order)
        facts=[f"{order[i]} before {order[j]}" for i,j in [(0,2),(1,2),(2,4),(1,3),(3,5),(4,5)]]
        yield "ordering",f"Schedule six distinct jobs A through F, one at a time. Constraints: {', '.join(facts)}. How many distinct schedules satisfy all constraints and place {order[rep]} before {order[3+rep]}?",sum(all(p.index(f[0])<p.index(f[-1]) for f in facts) and p.index(order[rep])<p.index(order[3+rep]) for p in it.permutations(order))
        n=18+rep*4
        yield "elimination",f"Players 1 through {n} sit clockwise. Count 1,2,3 starting at player 1 and eliminate every third player, restarting at 1 with the next survivor. Which number wins?",winner(n)
        x,y,z=5+rep,4+rep,3
        yield "draws",f"A box has {x} red, {y} blue and {z} green distinct balls. How many unordered four-ball samples contain exactly two colors?",sum(math.comb(a+b,4)-math.comb(a,4)-math.comb(b,4) for a,b in it.combinations((x,y,z),2))
        total=700+rep*111
        yield "inclusion",f"How many positive integers up to and including {total} are divisible by exactly one of 4, 6 and 9?",sum(sum(i%a==0 for a in (4,6,9))==1 for i in range(1,total+1))
        vals=[rng.randrange(10,45) for _ in range(8)]
        yield "game",f"Coins left to right have values {vals}. Two players alternate taking one end coin each until empty. Both maximize their own total. What total can the first player guarantee?",game(vals)


def winner(n):
    i=0
    for k in range(2,n+1):
        i=(i+3)%k
    return i+1


def game(xs):
    if not xs:
        return 0
    return sum(xs)-min(game(xs[1:]), game(xs[:-1]))


def long_cases():
    rng = random.Random(131994)
    for budget in (1024, 2400, 3800):
        for kind in ("lookup","join","revision","sum","filter"):
            rows = [f"Lot L{i:03d} | zone {rng.choice('ABCDE')} | bin {rng.randrange(100,999)} | units {rng.randrange(10,99)}" for i in range(210)]
            rng.shuffle(rows)
            k = rng.randrange(100,980)
            target = f"L{rng.randrange(400,900)}"
            link = f"R{rng.randrange(110,900)}"
            if kind=="lookup":
                items=[(.05,f"Lot {target} | zone B | bin {k} | units 30")]
                q=f"Which bin contains lot {target}?"
                ans=k
            elif kind=="join":
                items=[(.12,f"Lot {target} | zone E | dispatch {link}"),(.69,f"Dispatch {link} | carrier C | bin {k}"),(.84,f"Dispatch R999 | carrier C | bin {k+1}")]
                q=f"Which bin belongs to the dispatch assigned to lot {target}?"
                ans=k
            elif kind=="revision":
                items=[(.08,f"Lot {target} | revision 2 | bin {k-3}"),(.44,f"Lot {target} | revision 8 | bin {k}"),(.89,f"Lot {target} | revision 5 | bin {k+5}")]
                q=f"Using the highest revision number for {target}, what is its bin?"
                ans=k
            elif kind=="sum":
                vals=rng.sample(range(11,90),3)
                items=[(p,f"Lot {target} | shipment {j} | units {v}") for j,(p,v) in enumerate(zip((.03,.51,.93),vals),1)]
                q=f"How many units in total are in the three shipments of lot {target}?"
                ans=sum(vals)
            else:
                vals=rng.sample(range(21,80),4)
                items=[(p,f"Lot {target} | bin {k+j} | status {flag} | units {v}") for j,(p,v,flag) in enumerate(zip((.13,.36,.58,.87),vals,("ready","hold","ready","ready")))]
                q=f"For lot {target}, which bin marked ready has the largest unit count?"
                ans=k+max((0,2,3),key=lambda j:vals[j])
            def prompt(n):
                parts=rows[:n]
                for pos,line in reversed(items):
                    parts.insert(int(n*pos),line)
                return "Use this inventory log.\n"+"\n".join(parts)+"\n"+q+" Return only the integer."
            lo,hi=0,len(rows)
            while lo<hi:
                m=(lo+hi+1)//2
                if lib.encode(c.template(prompt(m)).encode(),buf,4096) in range(1,budget+1):
                    lo=m
                else:
                    hi=m-1
            yield f"{budget}-{kind}",prompt(lo),ans


ADVANCED = {
    "cuts":"cuts(n,edges): Return sorted articulation vertices of a simple undirected graph with nodes 0..n-1 and edges [u,v]. Removing one must increase the total number of connected components. Graphs can be disconnected.",
    "rectangle":"area(grid): Find the largest axis-aligned rectangle of ones in a rectangular matrix of integer zeros and ones. Return its area, or 0 for empty. Use linear time in the cell count.",
    "schedule":"profit(jobs): Maximize profit choosing non-overlapping [start,end,profit] jobs. End may equal the next start. Jobs have positive duration but profits may be negative. Return the optimal total, allowing the empty selection.",
    "cycle":"steps(jumps): Given an array of nonnegative maximum forward jump lengths, return minimum jumps from index zero to the last index or -1 if unreachable. Length at least 1.",
    "split":"split(nums,k): Partition nums into exactly k nonempty contiguous groups and minimize the maximum group sum. Return that minimum. Entries can be NEGATIVE. 1 <= k <= len(nums) <= 80.",
    "walk":"walk(grid,k): Find the minimum moves in four directions from top left to bottom right in a nonempty rectangular grid. Integer ones are obstacles, integer zeros are open. You may cross up to k obstacles. Both endpoints are open. Return -1 if impossible.",
}


def paired_lengths():
    # Identical queries and answer records at every size. Only unrelated records change.
    rng = random.Random(57201)
    filler = [f"Ticket {i:04d}: office {rng.choice(['Alder','Beech','Cedar','Hazel','Birch'])}, "
              f"reference {rng.randrange(100,900)}, balance {rng.randrange(10,95)}, status {rng.choice(['open','closed'])}."
              for i in range(180)]
    rng.shuffle(filler)
    groups = [
        ("middle",[(.5,"Ticket 6712: office Fir, reference 721, balance 33, status open.")],
         "What is the reference on ticket 6712?",721),
        ("chain",[(.05,"Ticket 7995: assigned to team Badger."),(.53,"Team Badger uses office Larch."),
                  (.87,"Office Larch access code is 615."),(.95,"Office Elm access code is 516.")],
         "What is the office access code for the team assigned to ticket 7995?",615),
        ("conditional",[(.08,"Ticket 4387: office Pine, balance 83, status closed."),
                        (.46,"Ticket 4352: office Pine, balance 42, status open."),
                        (.81,"Ticket 4312: office Pine, balance 61, status open.")],
         "For office Pine, return the ticket number of the open ticket with the highest balance.",4312),
        ("ledger",[(.04,"Account 5011 opening balance is 72."),(.35,"Debit 17 from account 5011."),
                   (.62,"Credit 31 to account 5011."),(.83,"Debit 19 from account 5101."),
                   (.94,"Debit 8 from account 5011.")],
         "What is the final balance of account 5011?",78)]
    for key,items,question,answer in groups:
        def make(n):
            lines = filler[:n]
            for pos,item in reversed(items):
                lines.insert(int(pos*n),item)
            return "Read the records.\n"+"\n".join(lines)+"\n"+question+" Reply with the required integer alone."
        for target in (512,2048,4000):
            lo,hi=0,len(filler)
            while lo<hi:
                n=(lo+hi+1)//2
                if 0 < lib.encode(c.template(make(n)).encode(),buf,4096) <= target:
                    lo=n
                else:
                    hi=n-1
            yield "paired",f"{target}-{key}",make(lo),answer,32


def suite(extra=False):
    for key,task in (ADVANCED if extra else TASKS).items():
        yield "code",key,("Write a Python 3 function with this signature and behavior: "+task+
            " Return just Python code without markdown or examples. Standard library only, no input/output. Keep it concise."),None,384
    if extra:
        for i,(key,prompt,ans) in enumerate(it.islice(reasoning(),10)):
            yield "explain",f"{i}-{key}",prompt+" Give a brief mathematical justification, at most 100 words, then end with a separate line 'Answer: N' where N is the final integer.",ans,512
        return
    for i,(key,prompt,ans) in enumerate(reasoning()):
        yield "reason",f"{i}-{key}",prompt+" Return only the final integer, no explanation.",ans,32
    for key,prompt,ans in long_cases():
        yield "long",key,prompt,ans,32


if __name__=="__main__":
    import ctypes as C
    import torch
    import blackwell as b
    from blackwell import c,lib,root
    b.capacity=4096
    buf=(C.c_int*4096)()
    lib.enable_long_context()
    c.vocab=lib.load_model(b".local/models/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf",b".local/runtime/llama-b13810")
    if c.vocab!=262144:
        raise RuntimeError("load failed")
    try:
        cases=list(paired_lengths() if "--paired" in sys.argv else suite("--extra" in sys.argv))
        if "--retry" in sys.argv:
            rows=list(map(json.loads,Path(sys.argv[sys.argv.index("--retry")+1]).read_text().splitlines()))
            if len(rows)!=48:
                raise ValueError("expected complete extra run")
            keys={r["key"] for r in rows if r["finish_reason"]=="length"}
            cases=[(task,key,prompt,ans,1024) for task,key,prompt,ans,_ in suite(True) if key in keys]
            if not cases or len(cases)!=len(keys):
                raise ValueError("unexpected retry keys")
        for label,s,checkpoint in [("gemma",0,None),("baseline",.05,root/"stage3.pt"),("candidate",.15,root.parent/"progress02/stage2.pt")]:
            if checkpoint:
                c.adapter.load_state_dict(torch.load(checkpoint,weights_only=True))
                c.adapter.prior=torch.load(root/"prior.pt",weights_only=True)
                with torch.no_grad():
                    for r in c.adapter.reads:
                        r.query.mul_(.1)
            mode="gpu" if checkpoint else "native"
            b.configure(mode,s)
            for task,key,prompt,answer,limit in cases:
                result=b.generate(prompt,mode,s,limit)
                print(json.dumps(dict(model=label,task=task,key=key,answer=answer,**result)))
    finally:
        lib.shutdown_model()
