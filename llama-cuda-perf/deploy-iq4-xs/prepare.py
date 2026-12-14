from pathlib import Path
import os,configparser,shutil,json,difflib,subprocess
os.chdir(Path(__file__).resolve().parent)
os.umask(0o077)
saved=Path(Path('backup.path').read_text().strip())
cfg=Path('/opt/llama/model.ini')
svc='llama-vision.service'
units=Path.home()/'.config/systemd/user'
newconf='90-qwen4-iq4-xs.conf'
assert not (units/(svc+'.d')/newconf).exists()
orig=(saved/'model.ini').read_text()
assert cfg.read_text()==orig
alias='Qwen4-35B-A3B-text-think'
meta=json.loads(Path('../iq4-xs-quality/metadata.json').read_text())
d=Path('/opt/llama/lib/llama.cpp/models')
new=d/Path(meta['IQ4_XS']['shards'][0]['path']).name
old=Path(meta['Q4_K_M']['shards'][0]['path'])
head=orig.index('; Qwen4-35B-A3B：')
start=orig.index('['+alias+']\n')
comment='''; Qwen4-35B-A3B UD-IQ4_XS（两片共 29.84 GiB）。沿用 text-think 名称和默认采样。
; GTX 1660 Ti 6 GiB，131072 上下文、Q8_0 KV、896 MiB 专家缓存、32 MiB 预取。
; 当前预设显式开启思考，关闭投机解码，思考与正文共用 16384 token 输出上限。
'''
block='['+alias+']\nmodel = '+str(old)+'\n'
assert orig[start:].startswith(block)
text=orig[:head]+comment+orig[start:].replace(block,'['+alias+']\nmodel = '+str(new)+'\nreasoning = on\n',1)
text=text.replace('; 速度优先版：64k ctx + MTP 投机解码（+5~10%），显存 5.66GiB，余量仅 ~480MiB','; 以下为旧 Q4_K_M 的实测记录和未启用的 64k MTP 预设。\n'+orig[head:start].rstrip())
a,b=configparser.ConfigParser(interpolation=None),configparser.ConfigParser(interpolation=None)
a.read_string(orig);b.read_string(text)
assert a.sections()==b.sections()
for label in a.sections():
    z=dict(a[label])
    if label==alias:z.update(model=str(new),reasoning='on')
    assert z==dict(b[label]),label
Path('model.ini.new').write_text(text)
Path('preset.diff').write_text(''.join(difflib.unified_diff(orig.splitlines(True),text.splitlines(True),fromfile='model.ini (Q4_K_M)',tofile='model.ini (IQ4_XS)')))
Path(newconf).write_text('''[Unit]
Description=llama-server router (Qwen4-35B-A3B IQ4_XS thinking, on-demand models)

[Service]
# The model path and reasoning policy are per preset in /opt/llama/model.ini.
# Do not inherit user-session overrides that would apply to every model.
UnsetEnvironment=LLAMA_ARG_MODEL LLAMA_ARG_REASONING LLAMA_ARG_THINK_BUDGET
''')
test=Path('unit-check')
test.mkdir(exist_ok=True)
shutil.copy2(saved/svc,test/svc)
shutil.copytree(saved/(svc+'.d'),test/(svc+'.d'),dirs_exist_ok=True)
shutil.copy2(newconf,test/(svc+'.d')/newconf)
subprocess.run(['systemd-analyze','--user','verify',str(test/svc)],env={**os.environ,'SYSTEMD_UNIT_PATH':str(test.resolve())+':'},check=True)
print('Prepared. Only two active INI keys changed',alias,new)
