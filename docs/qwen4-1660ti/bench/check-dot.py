"""Compare activated CPU dot kernels against unpatched v1.2.0 on identical quantized rows."""
import ctypes as ct
import math, random, os, sys, struct
from pathlib import Path

root = Path(__file__).resolve().parent.parent
if os.environ.get('LD_PRELOAD') or os.environ.get('LD_LIBRARY_PATH'):
    sys.exit('Please unset LD_LIBRARY_PATH and LD_PRELOAD')
random.seed(9750)
cpu = [ct.CDLL(str(root/('build-'+arm)/'bin/libggml-cpu.so')) for arm in ('stock','fusion')]
quantlib = ct.CDLL(str(root/'build-stock/bin/libggml-base.so'))
maps = Path('/proc/self/maps').read_text()
assert '/opt/MATLAB/' not in maps and '/opt/llama/lib/' not in maps

def quant(k, xs):
    func = getattr(quantlib,'quantize_row_'+k+'_ref')
    func.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int64]
    func.restype=None
    quantized = ct.create_string_buffer(len(xs)*2+128)
    func((ct.c_float * len(xs))(*xs),quantized,len(xs))
    return quantized

def dot(lib,k,x,y,n):
    call = getattr(lib, 'ggml_vec_dot_'+k+'_q8_K')
    call.argtypes = [ct.c_int,ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_size_t,ct.c_int]
    call.restype = None
    ans = ct.c_float()
    call(n,ct.byref(ans),0,x,0,y,0,1)
    assert math.isfinite(ans.value)
    return ans.value

def floats(n, idx):
    if idx==0: return [0.0]*n
    if idx==1: return [1.0]*n
    if idx==2: return [(-1.0)**(i%2) for i in range(n)]
    if idx==3: return [0.0 if i%23 else float(i%7-3) for i in range(n)]
    if idx==4: return [random.uniform(-1,0) for _ in range(n)]
    return [random.uniform(-1,1)*(1+(i//32)%5) for i in range(n)]

for kind in ('q4_K','q5_K','iq4_xs'):
    assert ct.cast(getattr(cpu[0],'ggml_vec_dot_'+kind+'_q8_K'),ct.c_void_p).value != ct.cast(getattr(cpu[1],'ggml_vec_dot_'+kind+'_q8_K'),ct.c_void_p).value
    total = different = 0
    err=0
    for n in (256,512,1024,2048,4096):
        for idx in range(48):
            x=quant(kind,floats(n,idx))
            y=quant('q8_K',floats(n,idx+1))
            a,b=(dot(lib,kind,x,y,n) for lib in cpu)
            total+=1
            different+=int(struct.pack('f',a)!=struct.pack('f',b))
            err=max(err,abs(a-b))
    print(kind, 'rows',total,'different_float32_bits',different,'max_abs_err',err)
    assert err<0.0001
