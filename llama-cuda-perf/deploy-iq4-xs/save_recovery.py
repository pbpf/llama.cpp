"""Archive the prior setup and a standalone, guarded local switch-back script."""
from pathlib import Path
import json,os,shutil,subprocess,hashlib
os.chdir(Path(__file__).resolve().parent);os.umask(0o077)
def require(test,msg):
    if not test:raise RuntimeError(msg)
backup=Path(Path('backup.path').read_text().strip())
require(Path('ready').is_file(),'transfer incomplete')
require(Path('backup.sha256').read_bytes()==(backup/'SHA256SUMS').read_bytes(),'backup manifest mismatch')
old=Path('previous')
for f in old.rglob('*'):
    if f.is_file():require(f.read_bytes()==(backup/f.relative_to(old)).read_bytes(),'config changed')
target=Path.home()/'.local/state/llama.cpp'/backup.name
target.mkdir(mode=0o700,exist_ok=False)
shutil.copytree(old,target/'previous')
for n in ['Q4_K_M.json','IQ4_XS.json','IQ4_XS.sha256','backup.path','backup.sha256','ready','model.ini.new','preset.diff','rollback.sh','deploy.py','benchmark.py','check_router.py','reference-runtime.json','smoke.json','presets.old.json','presets.new.json','90-qwen4-iq4-xs.conf']:
    shutil.copy2(n,target/n)
for n in ['model.ini','llama-vision.service','llama-vision.service.d']:
    p=target/'previous'/n
    require(p.exists(),n)
(target/'README.md').write_text(f'''# Qwen4-35B-A3B 的 Q4_K_M 回退

旧配置和原先的 systemd 单元位于 [previous](previous/)。旧权重保留在 `/opt/llama/models/`，另外两片独立备份位于 [{backup}/models]({backup}/models/)。备份的权重和配置使用 [SHA-256 清单](backup.sha256) 校验。

在 IQ4_XS 服务正常运行、配置未被再次修改且没有任务时，以 __LOCAL_USER__ 身份执行以下命令即可恢复 Q4_K_M。脚本校验旧权重，检查配置与空闲状态，恢复旧预设，移除本次增加的服务配置，并重启路由后加载旧模型进行检查。保留两套权重。

```bash
bash "{target}/rollback.sh"
```

如日后更换整个 `/opt/llama/lib`，请保留 `/opt/llama/lib/llama.cpp/models/` 下的 IQ4_XS 权重。此处存放回退用的配置和脚本，8081 运行时不依赖本目录或 Data 盘。
''')
with (target/'SHA256SUMS').open('w') as f:
    for p in sorted(target.rglob('*')):
        if p.is_file() and p.name!='SHA256SUMS':print(hashlib.sha256(p.read_bytes()).hexdigest(),' '+str(p.relative_to(target)),file=f)
subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=target,check=True)
subprocess.run(['python3','-B','deploy.py','preflight'],cwd=target,check=True)
Path('recovery.path').write_text(str(target)+'\n')
print('Recovery files verified',target)
