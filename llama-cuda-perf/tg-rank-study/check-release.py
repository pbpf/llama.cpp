from pathlib import Path
from score import *
import os,re
installed=Path('/opt/llama/bin/llama-server').resolve().parents[1]
A=lab/'tg-k-scales'
B=lab/'tg-adaptive-rank'
names=[p.relative_to(A) for p in sorted((A/'lib').glob('*.so.*')) if not p.is_symlink()]+[Path('bin/llama-server')]
for rel in names:
    a,b,prod=[digest(p/rel) for p in (A,B,installed)]
    assert prod==a
    assert (a!=b)==(rel.name=='libllama.so.1.1.1')
    print(rel,a,b)
assert digest(lab/'tg-adaptive-control/lib/libllama.so.1.1.1')==digest(A/'lib/libllama.so.1.1.1')
assert digest(here/'adaptive.patch')==digest(here/'obj/tg-adaptive-rank/policy.patch')
assert digest(here/'llama-moe-cache.cpp')==digest(here/'obj/tg-adaptive-rank/llama-moe-cache.cpp')
