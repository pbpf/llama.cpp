from pipeline import *
unit='models/qwen4exp.cpp'
def build_unity(group):
    out=here/'obj'/f'qsa{group}'
    out.mkdir(exist_ok=True,parents=True)
    unity=Path('src/CMakeFiles/llama.dir/Unity/unity_10_cxx.cxx')
    generated=(root/unity).read_text()
    original_model=(lab/'source/src'/unit)
    model=(src/'src'/unit).read_text()
    assert original_model.read_text()==model
    for include in generated.splitlines():
        if include.startswith('#include'):
            original_source=Path(include.split('"')[1])
            assert original_source.read_bytes()==(src/'src/models'/original_source.name).read_bytes()
    # Use the native four-query Turing tile for Qwen4 prompt groups.
    model4=replace(model,'''        return ubatch.n_tokens <= 8*ubatch.n_seqs_unq && ubatch.n_tokens <= 64 ? 1 : 8;''','''        if (ubatch.n_tokens <= 8*ubatch.n_seqs_unq && ubatch.n_tokens <= 64) {
            return 1;
        }
        return 4;''')
    model4=model4.replace('a prompt shares one list per 8 tokens,','a prompt shares one list per 4 tokens,')
    model4=model4.replace('        return 4;\n    }\n\n    ggml_tensor * k_idxs', f'        return {group};\n    }}\n\n    ggml_tensor * k_idxs').replace('list per 4 tokens',f'list per {group} tokens')
    (out/'qwen4exp.cpp').write_text(model4)
    local=out/unity.name
    local.write_text(replace(generated,str(original_model),str(out/'qwen4exp.cpp')))
    target=str(unity)+'.o'
    cmdline=cmd(target)
    oldfile=cmdline[cmdline.index('-c')+1]
    cmdline[cmdline.index('-c')+1]=str(local)
    cmdline[cmdline.index('-o')+1]=str(out/'qwen4exp.o')
    cmdline[cmdline.index('-MF')+1]=str(out/'qwen4exp.d')
    cmdline[1:1]=['-I'+str(original_model.parent),'-ffile-prefix-map='+str(local)+'='+oldfile,
                '-ffile-prefix-map='+str(out/'qwen4exp.cpp')+'='+str(original_model)]
    subprocess.run(cmdline,env=env,cwd=root,check=True)
    (out/'qsa.patch').write_text(''.join(difflib.unified_diff(model.splitlines(True),model4.splitlines(True),
          'a/src/'+unit,'b/src/'+unit)))
    return out,{target:str(out/'qwen4exp.o')}
def create(group):
    name=f"qsa{group}"
    out,objects=build_unity(group)
    m={k:(old/k).read_text() for k in [h,f,c]}
    build(name,m,objects)
    p=here/(name+'.patch')
    p.write_bytes((lab/'iq4-policy/iq4-guard.patch').read_bytes()+(out/'qsa.patch').read_bytes())
    subprocess.run(['git','-C',str(src),'apply','--check',str(p)],env=env,check=True)
if __name__=='__main__':create(int(sys.argv[1]) if len(sys.argv)>1 else 4)
