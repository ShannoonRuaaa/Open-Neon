"""Different synthetic documents at each length. Score by independent reconstruction."""
import re
import random
from collections import Counter


def documents(rng,encode):
    for target in [4800,8900,13800]:
        for kind in ["transfer","parcel","ballot","meter","policy","escrow"]:
            ids=rng.sample(range(1000,9999),1050)
            main=ids[0]
            vals=rng.sample(range(10,90),12)
            a,b,c,d,e,f,g,h=ids[1:9]
            x,y,z,u,v,w,j,k=vals[:8]
            def unrelated(i):
                key=ids[i]
                p,q,t=rng.sample(range(10,90),3)
                return rng.choice([
                    f"Custody {key} at day {p} moves from vault {q} to vault {t}.",
                    f"Bag {key} loaded onto van {q} for terminal {t} at hour {p}.",
                    f"Permit {key} ballot {p} grants {q} points to bidder {t}.",
                    f"Meter {key} shift {p} reports start {q} and finish {q+t}.",
                    f"Region {key} policy {p} fee {q} discount {t} percent.",
                    f"Escrow {key} receipt {p} status valid value {q} multiplier {t}."
                ])
            fill=[unrelated(i) for i in range(30,1050)]
            if kind=="transfer":
                times=sorted(vals[:6])
                facts=[f"Custody {main} at day {day} moves from vault {l} to vault {r}."
                       for day,l,r in zip(times,[a,b,c,d,e,f],[b,c,d,e,f,g])]
                cutoff=times[3]
                ask=f"For custody {main}, which vault held it at the end of day {cutoff}? Apply transfers by day, including that day."
                ans=e
            elif kind=="parcel":
                facts=[f"Bag {main} uses seal {a}.",f"Seal {a} assigned to carrier {b}.",
                       f"Carrier {b} replaces van {c} with van {d}.",f"Van {d} goes to terminal {e}.",
                       f"Terminal {e} inbound code is {f}.",f"Van {c} goes to terminal {g}.",
                       f"Terminal {g} inbound code is {h}."]
                ask=f"What is the terminal inbound code for bag {main} after the van replacement?"
                ans=f
            elif kind=="ballot":
                facts=[f"Permit {main} ballot {idx} grants {p} points to bidder {t}." for idx,(p,t) in
                       enumerate(zip(vals[:8],[a,b,c,a,b,c,a,b]),1)]
                sums=[x+u+j,y+v+k,z+w]
                ans=min((a,b,c)[i] for i in range(3) if sums[i]==max(sums))
                ask=f"For permit {main}, total points for each bidder across all eight ballots. Which bidder ID has the highest total? Break ties in favor of the smallest ID."
            elif kind=="meter":
                facts=[f"Meter {main} shift {i} reports start {base} and finish {base+change}."
                       for i,(base,change) in enumerate(zip(vals[:6],vals[6:]),1)]
                facts.append(f"Meter {main} excludes shifts 2 and 5 from billing.")
                ans=sum(vals[i] for i in (6,8,9,11))
                ask=f"For meter {main} calculate the total billable change across six shifts. Each change is finish minus start. Respect any exclusions."
            elif kind=="policy":
                fees=rng.sample(range(200,800),4)
                facts=[f"Contract {main} follows region {a}.",f"Region {a} uses policy {y} for contract {main}.",
                       f"Contract {main} pays a fixed surcharge of {x} after discounts."]
                facts.extend(f"Region {a} policy {s} fee {p} discount {q} percent." for s,p,q in zip([z,y,w,u],fees,[v,j,k,x]))
                ans=fees[1]*(100-j)//100+x
                ask=f"For contract {main} find the charged amount. Use its assigned policy. Round the discounted fee down to an integer before adding the surcharge."
            else:
                facts=[f"Escrow {main} receipt {i} status {status} value {p} multiplier {q}."
                       for i,(status,p,q) in enumerate(zip(["valid","void","valid","valid","void","valid"],vals,[2,4,3,1,5,2]),1)]
                facts.append(f"Escrow {main} correction voids receipt 3.")
                ans=2*x+u+2*w
                ask=f"For escrow {main}, after corrections, what is the sum of value times multiplier over the remaining valid receipts?"
            rng.shuffle(facts)
            def make(n):
                lines=fill[:n]
                for i,line in reversed(list(enumerate(facts))):
                    lines.insert(round(n*(.025+.95*i/(len(facts)-1))),line)
                return "Use only these audit notes. Lines are shuffled.\n"+"\n".join(lines)+"\n"+ask+" Show a short calculation or justification. End with a separate line 'Answer: N' where N is the final integer."
            lo,hi=0,len(fill)
            while lo<hi:
                mid=(lo+hi+1)//2
                if 0<encode(make(mid))<=target:
                    lo=mid
                else:
                    hi=mid-1
            prompt=make(lo)
            assert target-45<=encode(prompt)<=target
            fields=[list(map(int,re.findall(r"\d+",s))) for s in prompt.splitlines()[1:-1]]
            records=[v for v in fields if v[0] in ids[:9]]
            assert len(records)==len(facts)
            if kind=="transfer":
                vault=None
                for _,day,src,dest in sorted(records):
                    if day<=cutoff:
                        assert vault is None or vault==src
                        vault=dest
                check=vault
            elif kind=="parcel":
                links={v[0]:v[-1] for v in records}
                check=main
                for _ in range(5):
                    check=links[check]
            elif kind=="ballot":
                scores=Counter()
                for _,idx,points,bidder in records:
                    scores[bidder]+=points
                check=min(scores,key=lambda i:(-scores[i],i))
            elif kind=="meter":
                excluded=next(row[1:] for row in records if len(row)==3)
                check=sum(end-start for _,i,start,end in filter(lambda r:len(r)==4,records) if i not in excluded)
            elif kind=="policy":
                region=next(s[-1] for s in records if s[0]==main and s[-1]>=1000)
                surcharge=next(s[-1] for s in records if s[0]==main and s[-1]<100)
                policy=next(s[1] for s in records if s[0]==region and s[-1]==main)
                _,_,fee,discount=next(s for s in records if len(s)==4 and s[1]==policy)
                check=fee+surcharge-(fee*discount+99)//100
            else:
                void=next(s[1] for s in records if len(s)==2)
                charges=re.findall(rf"Escrow {main} receipt (\d+) status valid value (\d+) multiplier (\d+)",prompt)
                check=sum(int(p)*int(q) for i,p,q in charges if int(i)!=void)
            assert ans==check,(kind,ans,check)
            yield f"{target}-{kind}",prompt,ans
