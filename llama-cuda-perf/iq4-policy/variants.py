from policy import *
import shutil
variants={'push':(12,4,0,0.5,4,4.375,0.5625),'lean':(12,4,0,0.5,5,4.375,0.5625),'even':(12,4,0,2.5,5,2.8125,1.0125),'hot':(5,4,0,2.5,4,2.8125,1.0125)}
def check(name,s):
    w=here/'obj'/name
    (w/'actual-policy.inc').write_text(extract(s))
    (w/'check.cpp').write_text(Path('../tg-rank-study/check-policy.cpp').read_text().replace('86, 277}','86, 277, 542, 778}'))
    subprocess.run('g++ -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -no-pie check.cpp -o check'.split(),cwd=w,env=build.env,check=True)
    with (w/'check.txt').open('w') as log:subprocess.run(['./check'],cwd=w,env=build.env,stdout=log,check=True)
    print(name,(w/'check.txt').read_text(),flush=True)
def make(name,mod,cpu='blend'):
    build.build(name,mod)
    lib='lib/libggml-cpu.so.1.2.0'
    shutil.copy2(here/cpu/lib,here/name/lib)
    check(name,mod[f])
if __name__=='__main__':
    for n in sys.argv[1:] or variants:make(n,{f:modify(variants[n])})
