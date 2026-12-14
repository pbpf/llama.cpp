from pathlib import Path
import re
backup=Path("backup")
b=(backup/'model.ini').read_bytes()
alias=b"[Qwen4-35B-A3B-text-think]\n"
start=b.index(alias)
end=b.index(b"\n\n",start)
tag=b'896 MiB GPU'
comment=b.rindex(tag,0,start)
assert b.count(b'\n',comment,start)==1
assert b[start:end].count(b'moe-cache-mib = 896\n')==1
desired=b[:comment]+b[comment:end].replace(tag,b'832 MiB GPU').replace(b'moe-cache-mib = 896\n',b'moe-cache-mib = 832\n')+b[end:]
assert len(desired)==len(b)
assert sum(x!=y for x,y in zip(desired,b))==4
for d in (Path('.'),backup):
    (d/'model.ini.installed').write_bytes(desired)
src=Path('retry/initial-switch.py').read_text()
src=src.replace('def health(release):','''ini=root/'model.ini'
def preset(release):
    return (backup/('model.ini.installed' if release==new else 'model.ini')).read_bytes()
def apply_preset(release):
    expected=preset(release)
    other=preset(old if release==new else new)
    check(len(other)==len(expected),'preset length changed')
    with ini.open('r+b',buffering=0) as f:
        fcntl.flock(f,fcntl.LOCK_NB|fcntl.LOCK_EX)
        current=f.read()
        if current==expected:return
        check(current==other,'unexpected config, refusing overwrite')
        changes=[i for i,(a,b) in enumerate(zip(other,expected)) if a!=b]
        start=min(changes)
        end=max(changes)+1
        try:
            check(os.pwrite(f.fileno(),expected[start:end],start)==end-start,'preset short write')
            os.fsync(f.fileno())
            check(ini.read_bytes()==expected,'preset mismatch')
        except BaseException:
            os.pwrite(f.fileno(),other[start:end],start)
            os.fsync(f.fileno())
            raise
def health(release):''')
src=src.replace("    def catalog(rows):", """    if release==new:
        args=next(row['status']['args'] for row in previous if row['id']=='Qwen4-35B-A3B-text-think')
        check(args[args.index('--moe-cache-mib')+1]=='896','unexpected previous preset')
        args[args.index('--moe-cache-mib')+1]='832'
    check(ini.read_bytes()==preset(release),'incorrect preset')
    def catalog(rows):""")
src=src.replace('    check_files()\n',"""    check_files()
    check(ini.read_bytes() in (preset(old),preset(new)),'model.ini modified since install')
    if rollback:
        check(info(first)[0]==23664328800,'unexpected model file size')
        subprocess.run(['sha256sum','--quiet','--check','snapshots.sha256','--ignore-missing'],cwd=backup,check=True)
        subprocess.run(['sha256sum','--quiet','--check','installed.sha256'],cwd=backup,check=True)
""")
src=src.replace("            config(not rollback)","            apply_preset(release)\n            config(not rollback)").replace("                config(False)","                apply_preset(old)\n                config(False)")
src=src.replace("        subprocess.run(['sha256sum','--quiet','--check','snapshots.sha256','--ignore-missing'],cwd=backup,check=True)","""        snapshot=(backup/'models'/name)
        baseline=(backup/'original.sha256').read_text().splitlines()[0].split()[0]
        check(subprocess.check_output(['sha256sum',str(snapshot)],text=True).split()[0]==baseline,'old model hash mismatch')""")
compile(src,'switch.py','exec')
for d in (Path('.'),backup):
    (d/'switch.py').write_text(src)
