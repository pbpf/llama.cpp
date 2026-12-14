"""Verify that a staged run boundary cannot skip selected rows or MMQ tail padding."""
from random import Random
rng=Random(7)
def segments(prefix,used):
    n=len(used)
    if prefix and prefix<n and used[prefix-1] and not used[prefix]:
        prefix-=1
    first=prefix
    while first<n:
        if not used[first]:
            first+=1
            continue
        last=first
        while last+1<n and used[last+1]:last+=1
        yield first,last
        first=last+1
def check(rows,prefix):
    # Each row has a first subregion (includes the MMQ padding) and a remaining subregion.
    mask=(1<<(2*prefix))-1
    for lo,hi in segments(prefix,rows):
        mask|=((1<<(2*(hi-lo+1)+(hi+1<len(rows))))-1)<<(2*lo)
    required=0
    for i,v in enumerate(rows):
        if v:required|=(7 if i+1<len(rows) else 3)<<(2*i)
    assert mask>> (2*len(rows))==0 and (mask&required)==required
n=0
for length in range(1,11):
    for k in range(1<<length):
        for prefix in range(length+1):
            check([(k>>i)&1 for i in range(length)],prefix)
            n+=1
for size in (136,144,176,210):
    for cap in (1,8,16,24,32,40,48,64):
        for _ in range(96):
            rate=rng.random()
            check([rng.random()<rate for i in range(256)],cap*256//size)
            n+=1
print('Verified expert selection coverage and MMQ boundary padding in',n,'simulated patterns.')
