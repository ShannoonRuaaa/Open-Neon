"""Sixteen new Python tasks with paired reference implementations."""
from collections import Counter
from itertools import combinations, product
from math import gcd, prod
from functools import lru_cache


def programs(r):
    def make(spec,inputs,f,g):
        tests=[]
        for args in inputs:
            y=f(*args)
            assert y==g(*args),(spec,args,y,g(*args))
            tests.append([args,y])
        return spec.split("(")[0],spec,tests

    arrays=[[],[0],[1,1,1],[-2,0,-2],[1,-1]*4]+[
        [r.randint(-4,4) for _ in range(r.randint(2,10))] for _ in range(65)]
    strings=["","a","aa","aaaa","abababa","abbab","abcabc"]+[
        "".join(r.choices("abc",k=r.randint(2,11))) for _ in range(63)]
    def windows(a):
        return [a[i:j] for i in range(len(a)) for j in range(i+1,len(a)+1)]
    def xor_pairs(a,k):
        seen=Counter()
        n=0
        for x in a:
            n+=seen[x^k]
            seen[x]+=1
        return n
    yield make("pairs(a,k): Count index pairs i<j where a[i] XOR a[j] equals k. Nonnegative integers.",
               [[[abs(x) for x in a],r.randrange(8)] for a in arrays],
               xor_pairs,lambda a,k:sum(x^y==k for x,y in combinations(a,2)))
    def balance(a):
        first={0:0}
        current=best=0
        for i,x in enumerate(a,1):
            current+=(x>0)-(x<0)
            best=max(best,i-first.setdefault(current,i))
        return best
    yield make("balanced(a): Return the maximum length of a contiguous slice with equally many positive and negative numbers. Zeros count toward length only. Empty slice allowed.",
               [[a] for a in arrays],balance,
               lambda a:max([0]+[len(w) for w in windows(a) if sum(x>0 for x in w)==sum(x<0 for x in w)]))
    def pal(s):
        dp=[0]+[100]*len(s)
        for j in range(1,len(s)+1):
            dp[j]=min(dp[i]+1 for i in range(j) if s[i:j]==s[i:j][::-1])
        return dp[-1]
    @lru_cache(None)
    def cut(s):
        if not s:
            return 0
        return 1+min(cut(s[i:]) for i in range(1,len(s)+1) if s[:i]==s[:i][::-1])
    yield make("pieces(s): Return the minimum number of nonempty palindromic substrings whose concatenation is s. Empty string gives 0.",
               [[s] for s in strings],pal,cut)
    def products(a):
        best=worst=ans=a[0]
        for x in a[1:]:
            best,worst=max(x,x*best,x*worst),min(x,x*best,x*worst)
            ans=max(ans,best)
        return ans
    yield make("maximum(a): Return the largest product of any NONEMPTY contiguous slice of a nonempty integer list.",
               [[a] for a in arrays if a],products,lambda a:max(map(prod,windows(a))))
    def inversion(a):
        return sum(x>y for x,y in combinations(a,2))
    def swaps(a):
        a=a[:]
        cnt=0
        for i in range(len(a)):
            while i and a[i]<a[i-1]:
                a[i],a[i-1]=a[i-1],a[i]
                cnt+=1
                i-=1
        return cnt
    yield make("swaps(a): Return the fewest adjacent swaps needed to sort integers in nondecreasing order. Duplicates allowed.",
               [[a] for a in arrays],inversion,swaps)
    def repeats(s):
        for size in range(1,len(s)+1):
            if all(c==s[i%size] for i,c in enumerate(s)):
                return size
        return 0
    yield make("period(s): Find the length of the shortest prefix of s whose infinite repetition starts with s. Last repeat may be partial. Return 0 for empty.",
               [[s] for s in strings],repeats,
               lambda s:next(i for i in range(1,len(s)+1) if s[i:]==s[:-i]) if s else 0)
    def separate(a):
        return sum(not(set(a[:i])&set(a[i:])) for i in range(1,len(a)))
    def clean(a):
        end=-1
        ans=0
        for i,x in enumerate(a[:-1]):
            end=max(end,len(a)-1-a[::-1].index(x))
            ans+=end==i
        return ans
    yield make("splits(a): Count cuts into a nonempty prefix and nonempty suffix such that no integer appears on both sides.",
               [[a] for a in arrays],separate,clean)
    def majority(a):
        return sorted(x for x,n in Counter(a).items() if n*3>len(a))
    yield make("frequent(a): Return a sorted list of distinct integers occurring strictly more than len(a)/3 times.",
               [[a] for a in arrays],majority,lambda a:sorted(set(x for x in a if a.count(x)>len(a)//3)))
    def subs(s):
        n=1
        last={}
        for x in s:
            n,last[x]=2*n-last.get(x,0),n
        return n-1
    yield make("distinct(s): Count different nonempty subsequence strings, not index sets. Lowercase input of length at most 35. Return exact count.",
               [[s] for s in strings],subs,
               lambda s:len({w for i in range(1,len(s)+1) for w in combinations(s,i)}))
    def hills(a):
        groups=[x for i,x in enumerate(a) if not i or x!=a[i-1]]
        return sum(x<y>z for x,y,z in zip(groups,groups[1:],groups[2:]))
    yield make("peaks(a): Count maximal equal-value runs strictly higher than both adjacent elements. Ignore runs touching either end.",
               [[a] for a in arrays],hills,
               lambda a:sum(a[i-1]<a[i] and a[j-1]>a[j] and len(set(a[i:j]))==1 for i,j in combinations(range(1,len(a)),2)))
    def cost(a):
        if not a:
            return 0
        dp=[0]
        for j in range(1,len(a)):
            dp.append(min(dp[i]+abs(a[j]-a[i]) for i in range(max(0,j-2),j)))
        return dp[-1]
    def rec(a):
        if len(a)<2:
            return 0
        return min(abs(a[i]-a[0])+rec(a[i:]) for i in range(1,min(3,len(a))))
    yield make("energy(a): From index 0 reach the final index by jumps of 1 or 2 indices. A jump costs the absolute difference of the endpoint values. Return minimum total cost or 0 if empty.",
               [[a] for a in arrays],cost,rec)
    def divs(a,k):
        counts=Counter([0])
        n=total=0
        for x in a:
            total=(total+x)%k
            n+=counts[total]
            counts[total]+=1
        return n
    yield make("divisible(a,k): Count nonempty contiguous slices with sum divisible by positive integer k. Input values can be negative.",
               [[a,r.randint(1,7)] for a in arrays],divs,
               lambda a,k:sum(sum(w)%k==0 for w in windows(a)))
    def erase(s):
        stack=[]
        for c in s:
            if stack and c==stack[-1]:
                stack.pop()
            else:
                stack.append(c)
        return "".join(stack)
    def slow(s):
        for i in range(1,len(s)):
            if s[i-1]==s[i]:
                return slow(s[:i-1]+s[i+1:])
        return s
    yield make("reduce_pairs(s): Repeatedly remove the leftmost adjacent pair of identical letters until none remain. Return the resulting string.",
               [[s] for s in strings],erase,slow)
    def water(a):
        return sum(min(max(a[:i+1]),max(a[i:]))-x for i,x in enumerate(a))
    def layers(a):
        ans=0
        for h in range(1,max(a,default=0)+1):
            walls=[i for i,x in enumerate(a) if x>=h]
            ans+=walls[-1]-walls[0]+1-len(walls)
        return ans
    yield make("rain(a): Return the volume of trapped rainwater over nonnegative integer histogram heights of unit width, with open ends.",
               [[[abs(x) for x in a]] for a in arrays],water,layers)
    def coprime(n):
        x=n
        for d in range(2,n+1):
            if n%d==0:
                x-=x//d
                while n%d==0:
                    n//=d
        return x
    yield make("phi(n): For positive integer n return how many integers from 1 to n inclusive are relatively prime to n.",
               [[n] for n in range(1,101)],coprime,lambda n:sum(gcd(x,n)==1 for x in range(1,n+1)))
    def par(s):
        return sum(sum(n%2 for n in Counter(w).values())<=1 for w in windows(s))
    def masks(s):
        seen=Counter([0])
        ans=x=0
        for c in s:
            x^=1<<(ord(c)-97)
            ans+=seen[x]+sum(seen[x^(1<<i)] for i in range(3))
            seen[x]+=1
        return ans
    yield make("rearrange(s): Count nonempty contiguous substrings by position whose letters can be rearranged into a palindrome. Input uses only a,b,c.",
               [[s] for s in strings],par,masks)
