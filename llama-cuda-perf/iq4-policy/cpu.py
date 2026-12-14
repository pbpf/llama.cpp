from build import *
native=lab/'build-tg-native'
cpu='ggml/src/ggml-cpu/ggml-cpu.c'
quant='ggml/src/ggml-cpu/arch/x86/quants.c'
def make(name,parent,files):
    work=here/'obj'/name;work.mkdir(exist_ok=True,parents=True)
    out=here/name
    if not out.exists():shutil.copytree(here/parent,out,symlinks=True)
    def recipe(t):
        s=subprocess.check_output(['ninja','-t','commands',t],env=env,cwd=native,text=True).strip().splitlines()[-1]
        assert '/opt/llama/lib' not in s and '/opt/MATLAB' not in s
        return shlex.split(s)
    patch=''
    rep={}
    for unit,baseobj in [(cpu,lab/'tg-iq4-study/control/ggml-cpu.o'),(quant,lab/'tg-k-scales-study/build/quants.o')]:
        orig=(src/unit).read_text()
        key='ggml/src/CMakeFiles/ggml-cpu.dir/'+unit[9:]+'.o'
        if unit not in files:
            rep[key]=str(baseobj);continue
        file=work/unit;file.parent.mkdir(exist_ok=True,parents=True)
        file.write_text(files[unit])
        patch+=''.join(difflib.unified_diff(orig.splitlines(True),files[unit].splitlines(True),'a/'+unit,'b/'+unit))
        c=recipe(key)
        if c[0]=='ccache':c.pop(0)
        obj=work/(file.name+'.o')
        c[c.index('-MF')+1]=str(obj)+'.d'
        c[c.index('-o')+1]=str(obj)
        c[c.index('-c')+1]=str(file)
        c[1:1]=['-I'+str((lab/'source'/unit).parent)]
        subprocess.run(c,cwd=native,env=env,check=True)
        rep[key]=str(obj)
    (work/'cpu.patch').write_text(patch)
    target='bin/libggml-cpu.so.1.2.0'
    tmp=work/Path(target).name
    rep[target]=str(tmp)
    c=recipe(target)[2:-2]
    assert all(k in c for k in rep)
    for i,v in enumerate(c):
        if v.startswith('-Wl,--dependency-file='):c[i]=f'-Wl,--dependency-file={work}/linkcpu.d'
        elif v.startswith('-Wl,-rpath,'):c[i]=v.replace(r'\$','$')
        elif v.startswith('bin/libggml') and v not in rep:c[i]=str(base/'lib'/Path(v).name)
        elif v in rep:c[i]=rep[v]
    subprocess.run(c,cwd=native,env=env,check=True)
    if name=='sham':assert sha(tmp)==sha(base/'lib'/tmp.name)
    (work/'cpu.sha256').write_text(sha(tmp))
    os.replace(tmp,out/'lib'/tmp.name)
    ld=subprocess.check_output(['ldd',str(out/'bin/llama-server')],env=env,text=True)
    assert all(p not in ld for p in ['not found','/opt/MATLAB/','/opt/llama/lib/'])
    print(name,sha(out/'lib'/tmp.name),'cpu patch',len(patch))
def blended():
    x=(src/quant).read_text()
    y=(lab/'tg-iq4-study/blend'/quant).read_text()
    def block(s):
        i=s.index('#if defined __AVX2__',s.index('void ggml_vec_dot_iq4_xs_q8_K('))
        return s[i:s.index('#elif defined __AVX__',i)]
    assert x.count(block(x))==1
    return x.replace(block(x),block(y))
if __name__=='__main__':
    make('sham','base',{})
    make('blend','base',{quant:blended()})
