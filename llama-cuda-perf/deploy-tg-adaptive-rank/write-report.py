from pathlib import Path
import json,shutil
d=Path.cwd()
b=(d/'backup').resolve()
rep=json.loads((d/'verify-production.json').read_text())
assert rep['health']=='ok' and rep['web_ui']==200 and rep['reference'].endswith('c832')
assert len(rep['tests'])==4 and all(r['same_as_rank'] and r['timings']['predicted_n']==192 for r in rep['tests'])
assert rep['tuning']['LLAMA_MOE_CACHE_ADAPTIVE']=='1'
gpu=max(int(r.split(',')[0]) for r in (d/'production.gpu.log').read_text().splitlines() if r.split(',')[0].isdigit())
rows=[]
for test in rep['tests']:
    t=test['timings']
    rows.append('| {} | {} | {} | {:.2f} | {:.2f} |'.format(test['case'],t['prompt_n'],t['predicted_n'],t['prompt_per_second'],t['predicted_per_second']))
s=f"""# Qwen4 安装记录

2026-12-14，服务 [127.0.0.1 的 8081 端口](http://127.0.0.1:8081/) 已启用单步版 tg-adaptive-rank。原 tg-k-scales 的 17 个命令入口已切到 [{rep['release']}]({rep['release']})。服务环境启用 LLAMA_MOE_CACHE_ADAPTIVE=1。路由和模型进程均使用该版本的私有库和 CUDA 13.0，未加载 /opt/llama/lib 或 MATLAB 的库。

## 权重与配置

- [两片 SHA-256]({d}/installed.sha256) 中第一片与 Download 下提供的完整文件一致，第二片的 SHA-256 与安装前一致，文件未替换。第一片变更限于 [blk.40 的 30 个 MTP 张量]({b}/changed-tensors.txt)。当前按单步版保留 spec-type = none，普通解码不使用 MTP 头。
- [model.ini](/opt/llama/model.ini) 仅调整 Qwen4-35B-A3B-text-think 的专家缓存及对应注释，从 896 调到 832 MiB。上下文 131072，批量 2048，微批量 512，KV 为 Q8_0，8 线程，CPU 分担参数 0.9。
- 896 MiB 配合微批量 512 时，正式服务在第二组测试中因 [CUDA Graph 显存不足]({d}/retry/initial-error.log) 退出了模型进程。独立测试中，896 MiB 配合微批量 256 和 832 MiB 配合微批量 512 均通过了三个短提示，440 token 的预填充速度分别为 169.60 和 235.37 token/s。选用后者保留较大的微批量，并增加显存余量。

## 正式端口验证

每种输入跑一次，先预热再连续生成，全部输出哈希与同设置的独立进程逐项一致。PP、TG 单位为 token/s。这次验证没有对旧版重新做同设置 A/B，不能直接套用 896 MiB 时的提速比例。

| 测试 | 输入 | 输出 | PP | TG |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

整卡采样峰值 {gpu} MiB。长提示实际输入 16384 token。显存余量有限，同时运行其他 GPU 程序仍有显存不足的风险。[正式进程、运行参数及输出校验]({d}/verify-production.json) · [独立测试记录]({d}/retry/benchmarks.jsonl) · [服务日志摘录]({d}/service-check.log)

## 恢复安装前版本

[备份]({b}) 包含旧安装包、命令入口、服务和预设、完整的旧第一分片。第二分片保留原件，备份目录内为指向该原件的链接。旧程序目录仍保留。

如需回滚，先等所有模型都卸载，再以 __LOCAL_USER__ 身份执行 [rollback.sh]({b}/rollback.sh)。该脚本校验文件后恢复旧第一分片、命令入口、896 MiB 预设，移除本次添加的服务环境配置并重启。若原位配置或模型已另行修改，脚本会中止。已在临时目录验证入口、预设与服务覆盖文件的恢复，线上未实际回滚。
"""
(d/'README.md').write_text(s)
for name in ('README.md','verify-production.json','service-check.log','check-restore.log','verify-weights.log'):
    shutil.copy2(d/name,b/name)
print(*rows,sep='\n')
print('Peak',gpu)
