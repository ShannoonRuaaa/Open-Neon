"""Paired independent solutions for fresh integer reasoning problems."""
from collections import Counter
from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb, factorial, prod


def questions(rng):
    for rep in range(2):
        n=7+rep
        a,b=rng.sample(range(2,n),2)
        count=sum(all(i!=j for i,j in enumerate(p,1)) and p[a-1]==b for p in permutations(range(1,n+1)))
        derangements=sum((-1)**j*factorial(n)//factorial(j) for j in range(n+1))
        yield "letters",f"{n} letters numbered 1 to {n} are randomly placed one per numbered envelope. How many assignments put no letter in its matching envelope and letter {a} into envelope {b}?",count,derangements//(n-1)

        n=7+rep
        k=3+rep
        groups=sum(len(set(p))==k for p in product(range(k),repeat=n))//factorial(k)
        @lru_cache(None)
        def stirling(x,y):
            if min(x,y)==0:
                return int(x==y)
            return stirling(x-1,y-1)+y*stirling(x-1,y)
        yield "partitions",f"In how many ways can {n} distinct specimens be partitioned into exactly {k} unlabeled nonempty groups?",groups,stirling(n,k)

        n=5+rep
        start=10*n+7
        end=start+72
        total=sum(str(x).count(str(n)) for x in range(start,end+1))
        tens=max(0,min(end,n*10+9)-max(start,n*10)+1)
        ones=(end-n)//10-(start-1-n)//10
        yield "typeset",f"An editor prints every page number from {start} through {end} inclusive once in decimal. How many copies of the digit {n} are printed?",total,tens+ones

        a,b,c=sorted(rng.sample(range(2,12),3))
        n=22+rep*3
        @lru_cache(None)
        def paths(k):
            return int(k==0) if k<=0 else sum(paths(k-d) for d in (a,b,c))
        z=0
        for i,j,k in product(range(n//a+1),repeat=3):
            if a*i+b*j+c*k==n:
                z+=comb(i+j+k,i)*comb(j+k,j)
        yield "strides",f"Starting at zero take jumps of {a}, {b} or {c} units forward. How many different ordered sequences end exactly at {n}?",paths(n),z

        n=11+rep
        words=["".join(p) for p in product("01",repeat=n)]
        y=sum("000" not in w and "111" not in w for w in words)
        z=2*sum(comb(n-i,i) for i in range(n//2+1))
        yield "binary",f"How many binary strings of length {n}, allowing initial zeros, have no run of three or more identical bits?",y,z

        teeth=rng.sample(range(15,55),4)
        a,b,c,d=teeth
        from fractions import Fraction
        ratio=Fraction(a*c,b*d)
        m=ratio.denominator
        z=next(i for i in range(1,b*d+1) if i*a*c%(b*d)==0)
        yield "gears",f"A gear with {a} teeth drives a {b}-tooth gear on the same shaft as a {c}-tooth gear (the latter two rotate together). The {c}-tooth gear drives the {d}-tooth output. What is the smallest positive integer number of turns of the input that gives an integer number of output turns?",m,z

        n=7+rep
        a=3+rep
        n=120+rep*60
        k=2+rep
        y=Fraction(n,2)
        for _ in range(k):
            y*=Fraction(3,4)
        z=Fraction(n*3**k,2*4**k)
        yield "mix",f"A vat contains {n} liters of a thoroughly mixed solution that is half dye by volume. Each round, remove one quarter of the mixture and replace it by the same volume of pure water, then mix. After {k} rounds how many milliliters of dye remain? Round down to an integer.",int(y*1000),int(z*1000)

        n=120+rep*60
        delay=12+rep*6
        rate=Fraction(1,n)+Fraction(1,n+60)
        time=(1-Fraction(delay,n))/rate+delay
        z=next(t for t in range(delay,n+1) if t*(n+60)+(t-delay)*n>=n*(n+60))
        yield "work",f"One printer finishes a divisible job in {n} minutes, another in {n+60}. The faster starts alone. After {delay} minutes the slower also starts and both continue at constant rates. How many minutes from the initial start until completion, rounded UP?",-(-time.numerator//time.denominator),z

        m,n=5+rep,6+rep
        y=sum((b-a)*(d-c)%2==1 for a,b in combinations(range(m+1),2) for c,d in combinations(range(n+1),2))
        odd=lambda x: ((x+1)//2)*((x+2)//2)
        yield "gridarea",f"An {m} by {n} grid of unit squares is drawn. How many axis-aligned rectangles with corners at grid intersections have odd area?",y,odd(m)*odd(n)

        a,b,c=rng.sample(range(2,7),3)
        cards=[1]*a+[2]*b+[3]*c
        total=sum(sum(t)==7 for t in combinations(cards,4))
        z=sum(comb(a,i)*comb(b,j)*comb(c,k) for i,j,k in product(range(5),repeat=3) if i+j+k==4 and i+2*j+3*k==7)
        yield "cards",f"A box has {a} distinct cards labeled 1, {b} labeled 2 and {c} labeled 3. How many unordered sets of four distinct cards have labels summing to 7?",total,z

        n=6+rep
        opts=list(permutations(range(n)))
        total=sum(all((p[i]-i)%n not in (0,1) for i in range(n)) for p in opts)
        @lru_cache(None)
        def seats(i,remain):
            if i==n:
                return 1
            return sum(seats(i+1,remain-{j}) for j in remain if j not in (i,(i+1)%n))
        yield "seminar",f"There are {n} numbered seats and {n} numbered guests, both indexed 0 to {n-1}. Guest i may occupy neither seat i nor seat (i+1) modulo {n}. How many one-to-one seating assignments are possible? Rotations count separately.",total,seats(0,frozenset(range(n)))

        n=127+rep*34
        a,b=7+rep,13+rep
        y=min(a*x+b*t for x in range(n) for t in range(n) if 6*x+11*t>=n)
        dp=[0]
        for i in range(1,n+1):
            dp.append(min(dp[max(0,i-6)]+a,dp[max(0,i-11)]+b))
        yield "purchase",f"A workshop needs at least {n} bolts. Packs of six cost {a} dollars and packs of eleven cost {b} dollars. Any mix and extra bolts are allowed. What is the minimum total dollar cost?",y,dp[n]
