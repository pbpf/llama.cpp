from pathlib import Path
from analyze import data,grouped,table
import statistics as st
from audit import audit
rows=audit()
screen=rows[:9]; verify=rows[9:]
summary=sorted(grouped(verify),key=lambda z:z['cache'])
base,big=summary
pairs=[]
for i in range(0,10,2):
    a,b=sorted(verify[i:i+2],key=lambda v:v['cache'])
    assert a['cache']==896 and b['cache']==1280 and a['label'][-1]==b['label'][-1]
    pairs.append(dict(pair=a['label'][-1],first=verify[i]['cache'],pp896=a['pp'],tg896=a['tg'],pp1280=b['pp'],tg1280=b['tg'],delta_pp=b['pp']-a['pp'],delta_tg=b['tg']-a['tg'],saved_s=a['server_s']-b['server_s']))
table('pairs.tsv',pairs)
report=['# IQ4_XS 在 GTX 1660 Ti 上的专家缓存对比','',
'**建议正式服务保留 896 MiB 专家缓存与 32 MiB 预取。** 在当前这组 16K 输入上，896 和 1280 MiB 两种配置都在五轮独立确认中逐轮超过 PP 280、TG 30 token/s。1280 MiB 是扩容方案里值得保留的候选。它略快，但整卡显存余量只剩约 103 MiB。','',
f'1280 MiB 将五轮汇总 PP 提高 {(big["pp"]/base["pp"]-1)*100:.2f}%，TG 提高 {(big["tg"]/base["tg"]-1)*100:.2f}%。处理 16,384 个输入并生成 192 个输出的平均服务端时间由 {base["avg_s"]:.3f} 秒降到 {big["avg_s"]:.3f} 秒，每次省 {base["avg_s"]-big["avg_s"]:.3f} 秒。五对中 PP 都是 1280 较高，TG 有三对较高、两对较低。','',
'## 独立确认','','|专家缓存 MiB|每轮双达标|PP 汇总|PP 最低至最高|TG 汇总|TG 最低至最高|整卡峰值 MiB|余量 MiB|小批量命中率|','|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for v in summary:
    report.append('| {cache} | {both}/{n} | {pp:.2f} | {pp_min:.2f}–{pp_max:.2f} | {tg:.2f} | {tg_min:.2f}–{tg_max:.2f} | {MiB} | {headroom} | {hit:.2f}% |'.format(**v))
report+=['','|配对|先测 MiB|896 PP|896 TG|1280 PP|1280 TG|1280 节省秒数|','|---|---:|---:|---:|---:|---:|---:|']
for v in pairs:
    report.append('| {pair} | {first} | {pp896:.2f} | {tg896:.2f} | {pp1280:.2f} | {tg1280:.2f} | {saved_s:+.3f} |'.format(**v))
report+=['','PP 和 TG 均按总 token 数除以总时间汇总。整卡显存每 200 毫秒采一次，余量按 6144 MiB 减去驱动保留的 215 MiB 和观测峰值估算。实际缓存按完整专家分配，896 与 1280 MiB 预算分别分配 895.38 与 1278.88 MiB。命中率统计整个进程中不超过 8 个 token 的微批量，包括热身和短提示。','',
'## 初筛与预取对照','','|运行顺序|专家缓存 MiB|预取 MiB|PP|TG|同时过线|整卡峰值 MiB|','|---:|---:|---:|---:|---:|---|---:|']
for idx,v in enumerate(screen,1):
    report.append(f'| {idx} | {v["cache"]} | {v["prefetch"]} | {v["pp"]:.2f} | {v["tg"]:.2f} | '+('是' if v['both'] else '否')+f' | {v["MiB"]} |')
report+=['','- 1312 MiB 仅一轮。与 1280 MiB 的初筛相比，PP 高 0.08 token/s，TG 低 0.47 token/s，显存占用再增加 32 MiB。按[筛选规则](confirm.md)优先选 1280 MiB 做独立确认。','- 固定 1280 或 1216 MiB 专家缓存时，64 MiB 预取的 PP 都低于 32 MiB。同一缓存容量下四个样本的输出哈希一致。两组 64 MiB 预取均未过 PP 线。每组仅一轮。','',
'## 口径与适用范围','',
'- 2026-12-14，i7-9750H、GTX 1660 Ti 6 GiB。共 19 个独立的新进程、76 个计时请求，含 9 轮筛选与 10 轮确认。通过条件为本轮 PP 严格大于 280 且 TG 严格大于 30。每个进程使用当前安装的 llama-server 和 NVMe 上的 IQ4_XS 两个实体分片，独立回环端口。','- 固定 131072 上下文、批量 2048、微批量 512、Q8_0 KV、单并发、8 线程、poll 1、自适应专家缓存、CPU 分担参数 0.9、GPU 采样、关闭投机解码。保留默认思考开关。16K 项沿用原始 completion 测速，测量固定长度输出，不代表聊天自然结束的耗时。','- 热身输出 16 个 token。随后依次使用 440、69、69、16384 个输入 token，每个请求均生成 192 个输出，禁用提示复用。长输入温度 0、seed 42。PP 计 16384 个输入，首个输出来自预填充，TG 计后续 191 步。加载与短提示用时不计入 16K 结果。','- 确认阶段各轮模型加载均约 4.2 秒，长请求监测期间的进程磁盘读取增量和主缺页增量均为零。CPU 有热降频记录，桌面用量和系统负载仍会影响速度。结果只适用于本次热加载、固定输入和负载条件。上次[旧位置的 1280 MiB 实测](../iq4-xs-ab/README.md)有一轮 279.58 / 27.18，不能据本次 5/5 推断任意负载下均达标。','- 输入哈希逐项一致。相同容量下输出哈希可复现，896 与 1280 MiB 的 16K 续写哈希不同，各自与上次同档测速相符。对比反映各配置的实际生成速度，包含生成路径变化。没有做强制逐 token 回放或质量评分。','- 用户允许临时卸载已空闲的模型。完成后已恢复 IQ4_XS，8081 健康检查正常，原路由 PID 372233、配置、程序和权重文件元数据保持不变。未部署实验参数。','',
'## 原始记录','',
'[十轮确认汇总](confirm.tsv) · [配对结果](pairs.tsv) · [全部 19 轮](trials.tsv) · [76 项计时及哈希](cases.tsv) · [核验输出](audit.log) · [测试日志](tests.log) · [初始方案](plan.md) · [补充对照](supplemental.md) · [显存和热状态样例](confirm-1280-32-a.monitor)','']
Path('README.md').write_text('\n'.join(report).replace('[显存和热状态样例](confirm-1280-32-a.monitor)','[热状态样例](confirm-1280-32-a.monitor) · [显存样例](confirm-1280-32-a.gpu.log)'))
