"""Independent small-case oracles for the second confirmation."""
from collections import Counter
from itertools import combinations, permutations, product, accumulate
from math import prod
from functools import lru_cache


def tasks(r):
    def task(spec,inputs,f,g):
        tests=[]
        for args in inputs:
            a,b=f(*args),g(*args)
            assert a==b,(spec,args,a,b)
            tests.append((args,a))
        return spec.split("(")[0],spec,tests

    arrays=[[],[0],[1],[1,-2,1],[-3,-3],[-3,-2,-1],[0,0,0],[1,2,1,2,3]]+[
        [r.randint(-4,5) for _ in range(r.randint(2,10))] for _ in range(56)]
    strings=["","a","aa","aaa","aba","abbab","abcabc","abca"]+[
        "".join(r.choices("abc",k=r.randint(2,10))) for _ in range(56)]
    def slices(s):
        return [s[i:j] for i,j in combinations(range(len(s)+1),2)]

    def rises(a):
        dp=[]
        for i,x in enumerate(a):
            dp.append(1+max([0]+[dp[j] for j in range(i) if a[j]<x]))
        return max(dp,default=0)
    yield task("removals(a): Return the fewest elements to delete to leave a strictly increasing sequence. Integers may repeat. Empty input gives zero.",
        [[a] for a in arrays],lambda a:len(a)-rises(a),
        lambda a:next(len(a)-k for k in range(len(a),-1,-1) if any(list(t)==sorted(set(t)) for t in combinations(a,k))))

    def sums(a):
        seen={0}
        for x in a:
            seen|={s+x for s in seen}
        return len(seen)
    yield task("totals(a): Count distinct subset sums of a list of integers, including the empty sum. Length at most 20. Negative values allowed.",
        [[a] for a in arrays],sums,lambda a:len({sum(c) for i in range(len(a)+1) for c in combinations(a,i)}))
    def runs(a):
        if not a:
            return 0
        x=max(a)
        return x if x<0 else max(max(sum(a[i:j]) for i,j in combinations(range(len(a)+1),2)),
                                   sum(a)-min(sum(w) for w in slices(a)))
    yield task("ring(a): Return the largest sum of a nonempty run of consecutive elements of the circular integer list a. Each index may be used at most once. Return 0 if empty.",
        [[a] for a in arrays],runs,lambda a:max([sum((a+a)[i:i+k]) for i in range(len(a)) for k in range(1,len(a)+1)] or [0]))

    def pairs(a):
        seen=Counter(a)
        return sum(n*(n-1)//2 for n in seen.values())
    yield task("equal_trip_distance(a): Sum j-i over all pairs i<j with a[i]==a[j]. Return an integer.",
        [[a] for a in arrays],lambda a:sum(j-i for i,j in combinations(range(len(a)),2) if a[i]==a[j]),
        lambda a:sum(pairs(a)-pairs(a[:k])-pairs(a[k:]) for k in range(1,len(a))))

    def rotate(s):
        return min((s[i:]+s[:i] for i in range(len(s))),default="")
    yield task("canonical(s): Return the lexicographically smallest circular rotation of string s. Include s itself. Empty input gives the empty string.",
        [[s] for s in strings],rotate,lambda s:min((s+s)[i:i+len(s)] for i in range(len(s)+1)))
    @lru_cache(None)
    def subseq(a,b):
        if not a or not b:
            return 0
        if a[0]==b[0]:
            return 1+subseq(a[1:],b[1:])
        return max(subseq(a,b[1:]),subseq(a[1:],b))
    def allsub(s):
        return {p for i in range(len(s)+1) for p in combinations(s,i)}
    yield task("scs(a,b): Return the length of a shortest string containing both strings a and b as subsequences. Empty strings allowed.",
        [[s,r.choice(strings)] for s in strings],lambda a,b:len(a)+len(b)-subseq(a,b),
        lambda a,b:len(a)+len(b)-max(map(len,allsub(a)&allsub(b))))
    def rep(s):
        c=Counter(slices(s))
        return max([len(t) for t in c if c[t]>1] or [0])
    def brute(s):
        return max([k for i,j in combinations(range(len(s)),2) for k in range(1,len(s)-j+1)
                    if s[i:i+k]==s[j:j+k]] or [0])
    yield task("repeated(s): Return the length of the longest substring occurring at two different start positions. Overlap is allowed. Return zero if none.",
        [[s] for s in strings],rep,brute)
    def anagrams(s):
        return sum(pairs([tuple(sorted(w)) for w in slices(s) if len(w)==k]) for k in range(1,len(s)))
    yield task("anapairs(s): Return the number of unordered pairs of distinct substring occurrences that are anagrams, including identical text at different positions. Nonempty contiguous substrings only.",
        [[s] for s in strings],anagrams,lambda s:sum(Counter(x)==Counter(y) for x,y in combinations(slices(s),2)))

    def graph(n,p):
        return [[i,j] for i,j in combinations(range(n),2) if r.random()<p]
    graphs=[[n,graph(n,r.choice([.1,.3,.5,.7]))] for n in range(1,9) for _ in range(8)]
    def coloring(n,e):
        colors={}
        ans=1
        for i in range(n):
            if i in colors:
                continue
            ans*=2
            colors[i]=0
            todo=[i]
            while todo:
                j=todo.pop()
                for a,b in e:
                    if j not in (a,b):
                        continue
                    k=a+b-j
                    if k not in colors:
                        todo.append(k)
                        colors[k]=1-colors[j]
                    elif colors[k]==colors[j]:
                        return 0
        return ans
    yield task("colorings(n,edges): Count assignments of labeled colors 0 and 1 to all vertices of a simple undirected graph so every edge has different endpoint colors. Vertices 0..n-1, edges [u,v], isolated vertices allowed.",
        graphs,coloring,lambda n,e:sum(all(p[a]!=p[b] for a,b in e) for p in product([0,1],repeat=n)))
    def triangles(n,e):
        adj=[set() for _ in range(n)]
        for i,j in e:
            adj[i].add(j)
            adj[j].add(i)
        return sum(len(adj[i]&adj[j]) for i,j in e)//3
    yield task("triangles(n,edges): Count unordered triangles in a simple undirected graph on vertices 0..n-1. Each edge appears once as [u,v] with u<v.",
        graphs,triangles,lambda n,e:sum(all(list(x) in e for x in combinations(t,2)) for t in combinations(range(n),3)))
    def far(n,e):
        d=[[-1]*n for _ in range(n)]
        for s in range(n):
            d[s][s]=0
            todo=[s]
            for x in todo:
                for a,b in e:
                    if x in (a,b) and d[s][a+b-x]<0:
                        d[s][a+b-x]=d[s][x]+1
                        todo.append(a+b-x)
        return max(map(max,d))
    def floyd(n,e):
        d=[[0 if i==j else 99 for i in range(n)] for j in range(n)]
        for u,v in e:
            d[u][v]=d[v][u]=1
        for k,i,j in product(range(n),repeat=3):
            d[i][j]=min(d[i][j],d[i][k]+d[k][j])
        return max(t for row in d for t in row if t<99)
    yield task("diameter(n,edges): Return the largest finite shortest-path distance in an undirected unweighted graph, ignoring unreachable pairs. Return 0 if no edges. Nodes 0..n-1, edges [u,v], n>=1.",
        graphs,far,floyd)
    def clique(n,e):
        return max(len(t) for k in range(n+1) for t in combinations(range(n),k)
                   if all(list(x) in e for x in combinations(t,2)))
    def extend(v,e):
        if not v:
            return 0
        i=min(v)
        return max(extend(v-{i},e),1+extend({j for j in v if [i,j] in e},e))
    yield task("clique(n,edges): Return the maximum clique size for a simple undirected graph with vertices 0..n-1, 1<=n<=16. Each edge is given once as [u,v], u<v.",
        graphs,clique,lambda n,e:extend(set(range(n)),e))

    mats=[[[r.randint(-2,3) for _ in range(w)] for _ in range(h)] for h in range(1,5) for w in range(1,5) for _ in range(4)]
    def boxes(m):
        for i,k in combinations(range(len(m)+1),2):
            for j,l in combinations(range(len(m[0])+1),2):
                yield sum(sum(row[j:l]) for row in m[i:k])
    def strip(m):
        count=0
        for i in range(len(m)):
            v=[0]*len(m[0])
            for row in m[i:]:
                v=[a+b for a,b in zip(v,row)]
                count+=pairs(list(accumulate(v,initial=0)))
        return count
    yield task("zero_boxes(m): Count nonempty axis-aligned contiguous rectangular submatrices with sum zero in a nonempty rectangular integer matrix.",
        [[m] for m in mats],strip,lambda m:list(boxes(m)).count(0))
    def escape(m):
        dp=[[100]*len(m[0]) for _ in m]
        for i,row in enumerate(m):
            for j,x in enumerate(row):
                dp[i][j]=x+(min(dp[i-1][j] if i else 100,dp[i][j-1] if j else 100) if i+j else 0)
        return dp[-1][-1]
    def path(m):
        if len(m)==len(m[0])==1:
            return m[0][0]
        return m[0][0]+min(path(m[1:]) if len(m)>1 else 100,path([row[1:] for row in m]) if len(m[0])>1 else 100)
    yield task("minimum(m): Return the minimum sum along a path moving only right or down from top left to bottom right of a nonempty rectangular integer matrix. Include both endpoints, values may be negative.",
        [[m] for m in mats],escape,path)
    def diag(m):
        h,w=len(m),len(m[0])
        return [m[i][s-i] for s in range(h+w-1) for i in range(h) if 0<=s-i<w]
    yield task("diagonal(m): Flatten a nonempty rectangular matrix to a list ordered by increasing row+column, breaking ties by increasing row index.",
        [[m] for m in mats],diag,lambda m:[t[2] for t in sorted((i+j,i,x) for i,row in enumerate(m) for j,x in enumerate(row))])

    def chains(a):
        a=sorted(set(a))
        return max([len(s) for s in slices(a) if s[-1]-s[0]+1==len(s)] or [0])
    def tail(a,x):
        return 1+tail(a,x+1) if x in a else 0
    yield task("streak(a): Length of longest consecutive integer range present in a list, ignoring order and duplicates. Return zero if empty.",
        [[a] for a in arrays],chains,lambda a:max((tail(a,x) for x in a),default=0))
    def lonely(a):
        return [next((j-i for j in range(i+1,len(a)) if a[j]>x),0) for i,x in enumerate(a)]
    def stack(a):
        out=[0]*len(a)
        s=[]
        for i,x in enumerate(a):
            while s and a[s[-1]]<x:
                j=s.pop()
                out[j]=i-j
            s.append(i)
        return out
    yield task("waits(a): For each integer return the distance in indices to the first strictly larger element on its right, or 0 if none. Return a list.",
        [[a] for a in arrays],lonely,stack)
    def trail(a):
        best=0
        for w in slices(a):
            if len(set(w))==len(w):
                best=max(best,sum(w))
        return best
    def distinct(a):
        ans=0
        for i in range(len(a)):
            seen=set()
            for x in a[i:]:
                if x in seen:
                    break
                seen.add(x)
                ans=max(ans,sum(seen))
        return ans
    yield task("unique_sum(a): Maximum sum of a contiguous slice with no duplicate values. The empty slice is allowed. Negative integers can occur.",
        [[a] for a in arrays],trail,distinct)
