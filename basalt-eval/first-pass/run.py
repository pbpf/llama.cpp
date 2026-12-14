import os,sys,subprocess,mmap,resource,time
from pathlib import Path
import numpy as np
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
cases=['copy','original','sampling','long']
model='/opt/llama/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
nt=int(sys.argv[1]) if len(sys.argv)>1 else 191
order=sys.argv[2] if len(sys.argv)>2 else 'ABBABAAB'
nth=int(sys.argv[3]) if len(sys.argv)>3 else 8
routes=np.stack([np.fromfile(c+'.ids','<i4').reshape(191,40,8)[:nt] for c in cases])
layers=[list(map(int,row.split())) for row in Path('layers.txt').read_text().splitlines()]
total=sum(sum(row[-3:])*256 for row in layers)
fd=os.memfd_create('qwen4-basalt-expert-slices')
os.ftruncate(fd,total)
# Build only the expert blobs that are used. The backing file is anonymous and freed at exit.
print('Packing active experts in RAM',file=sys.stderr,flush=True)
with open(model,'rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as src,mmap.mmap(fd,total) as dst:
    base=0
    for row in layers:
        i=row[0]
        stride=sum(row[-3:])
        for e in np.unique(routes[:,:,i,:]).tolist():
            if e<0: continue
            dest=base+stride*e
            for off,n in zip(row[4:7],row[-3:]):
                a=off+n*e
                dst[dest:dest+n]=src[a:a+n]
                dest+=n
        base+=stride*256
    assert base==total
print('Ready',file=sys.stderr,flush=True)
env=dict(os.environ,GGML_CPU_FUSE_SINGLE_TOKEN_EXPERTS='1',GGML_CPU_SINGLE_TOKEN_EXPERT_THREADS=str(nth),GGML_CPU_EXPERT_PREFETCH_ROWS='8')
def replay(letter,n,rot,dump):
    engine='llama' if letter=='A' else 'basalt'
    file=model if letter=='A' else f'/proc/self/fd/{fd}'
    return subprocess.check_output(['./replay-'+engine,file,str(nth),str(n),str(rot),dump],env=env,text=True,pass_fds=(fd,))
for letter in 'AB':
    print(replay(letter,min(3,nt),0,letter+'.f32'),file=sys.stderr,flush=True)
a,b=[np.fromfile(c+'.f32','<f4').astype(np.float64) for c in 'AB']
assert a.size==b.size and a.size>0 and np.isfinite(a).all() and np.isfinite(b).all()
sim=np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))
print('validation n=',a.size,'cosine=',sim,'rel_l2=',np.linalg.norm(a-b)/np.linalg.norm(a),'max_abs=',np.max(abs(a-b)),file=sys.stderr,flush=True)
assert sim>0.999
print('run\tengine\tcase\tthreads\tsteps\tms_per_step\tmajor_faults\tminor_faults')
for idx,letter in enumerate(order):
    print('pass',idx+1,letter,time.strftime('%H:%M:%S'),file=sys.stderr,flush=True)
    for row in replay(letter,nt,(idx%4 + idx//4*2)%4,'-').splitlines():
        print(idx+1,row,sep='\t',flush=True)
os.close(fd)
