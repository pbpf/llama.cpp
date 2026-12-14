from pathlib import Path
from statistics import mean
from collections import Counter
import csv,json,subprocess
def read(p):return list(csv.DictReader(open(p),delimiter='\t'))
t=read('trials.tsv');m=read('cases.tsv')
a={r['run']:r for r in t}
assert set(a)==set('qk1 iq1 iq2 qk2 qk3 iq3 iq4 iqbig1'.split())
assert all(float(a[k]['load'])<10 for k in ('qk1','qk3','iq2','iq4','iqbig1'))
assert all(float(a[k]['load'])>=10 for k in ('qk2','iq1','iq3'))
for p in ['qk1','qk3']:
 assert Path(p+'.before').read_bytes()==Path(p+'.after').read_bytes()
assert Path('qk1.before').read_bytes()==Path('qk3.after').read_bytes()
for group in ['qk','iq']:
 for case in ['copy','original','sampling','long16384']:
  print('repeats',group,case,len(set(r['hash'] for r in m if r['case']==case and r['label'].startswith(group) and not r['label'].startswith('iqbig'))))
def measure(names,case='long16384'):
 rows=[r for r in m if r['label'] in names and (r['case']==case or (case=='short' and r['case']!='long16384'))]
 return dict(pp=sum(int(r['pp_n']) for r in rows)*1000/sum(float(r['pp_ms']) for r in rows),tg=191000*len(rows)/sum(float(r['tg_ms']) for r in rows),elapsed=mean(float(r['total_s']) for r in rows),wall=mean(float(r['wall_s']) for r in rows),pp_s=mean(float(r['pp_ms']) for r in rows)/1000,tg_s=mean(float(r['tg_ms']) for r in rows)/1000)
groups={'ABBA':(['qk1','qk2'],['iq1','iq2']),'热加载':(['qk1','qk3'],['iq2','iq4']),'全部 896 MiB':(['qk1','qk2','qk3'],['iq1','iq2','iq3','iq4'])}
stats={}
for n,(u,v) in groups.items():
 x,y=measure(u),measure(v)
 stats[n]={'q':x,'iq':y,'change':{k:(y[k]/x[k]-1)*100 for k in x},'seconds_saved':x['elapsed']-y['elapsed'],'q_short':measure(u,'short'),'iq_short':measure(v,'short')}
 print(n,*(f"{k} {x[k]:.3f} -> {y[k]:.3f} ({stats[n]['change'][k]:+.2f}%)" for k in ('pp','tg','elapsed')))
big=measure(['iqbig1'])
print('IQ4_XS 1280 MiB',big)
Path('comparisons.json').write_text(json.dumps(dict(groups=stats,iq1280=big),ensure_ascii=False,indent=2))
lines=['# Qwen4-35B-A3B 两种 GGUF 量化实测','',
'2026-12-14，GTX 1660 Ti 6 GiB，i7-9750H，当前安装的 llama.cpp qwen4-1660ti-poll1。使用本机 /opt/llama/bin/llama-server，在独立回环端口上串行测试。正式路由进程未重启，测试前确认推理槽空闲，临时卸载了原模型，测试完已恢复原 Q4_K_M。正式程序、配置和两组文件的路径、大小、修改时间均未改动。','',
'## 16K 输入与 192 个输出','',
'| 样本 | 版本 | 轮数 | PP（token/s） | TG（token/s） | 预填充秒 | 解码秒 | 合计秒 |','|---|---|---:|---:|---:|---:|---:|---:|']
for n,(u,v) in groups.items():
 for name,ls in [('Q4_K_M',u),('IQ4_XS',v)]:
  r=measure(ls)
  lines.append(f"| {n} | {name} | {len(ls)} | {r['pp']:.2f} | {r['tg']:.2f} | {r['pp_s']:.2f} | {r['tg_s']:.2f} | {r['elapsed']:.2f} |")
lines.extend(['','三种汇总有重叠。首组顺序是 qk1、iq1、iq2、qk2。按同样设置补跑 qk3、iq3、iq4。热加载组仅列从启动到就绪少于 10 秒的轮次，具体为 qk1、qk3、iq2、iq4。这个分组只反映加载速度，无法完全排除系统缓存、温度、CPU 负载和磁盘读取的影响。','',
'| 轮次 | 模型 | 缓存 MiB | 加载秒 | PP | TG | 合计秒 | 显存峰值 MiB | 小批量命中率 | CPU 峰值 °C |',
'|---|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
for r in t:
 lines.append(f"| {r['run']} | {r['model'].removesuffix('-1280')} | {r['cache_budget_MiB']} | {float(r['load']):.2f} | {float(r['pp']):.2f} | {float(r['tg']):.2f} | {float(r['sec']):.2f} | {r['peak']} | {r['ubatch_le_8_hit_pct']}% | {r['max_cpu_C']} |")
lines.extend(['', '最后一轮 iqbig1 仅探索 IQ4_XS 能否用多出的显存扩大缓存。其余各轮预算都是 896 MiB。命中率来自整个进程所有不超过 8 个 token 的微批量，包含前面短提示的生成。整卡显存每 200 毫秒采样。','',
'## 测试条件与限制','',
'- 两个模型分别使用 /opt/llama/models 下的 UD-Q4_K_M 原配两片，以及 /home/benchmark/Download 下的 UD-IQ4_XS 原配两片。第一组位于 NVMe，第二组位于 SATA SSD。两个版本都含有 912 个相同名称和形状的张量。11 个 tokenizer 元数据字段完全相同。IQ4_XS 文件共 29.84 GiB，Q4_K_M 共 32.77 GiB。',
'- 使用当前新权重版本的 Q4_K_M 作为对照。131072 上下文、2048 批量、512 微批量、Q8_0 KV、单并发、8 线程、poll 和 poll-batch 为 1、32 MiB 预取、专家自适应缓存、CPU 分担参数 0.9、关闭 MTP。逐轮记录并核验了进程实际命令、环境、动态库映射和两片 GGUF。',
'- 每轮独立新进程，热身输出 16 个 token，依次测 440、69、69、16384 个输入 token，每项生成 192 个。关闭提示复用，实测 cache_n 为 0。长提示温度 0、种子 42。各组按总 token 数除以总用时，第一枚输出计入预填充，后续按 191 步计算 TG。合计是服务端预填充加解码时间，未计入加载和前面短提示的耗时。',
'- 每版按相同输入自然生成，量化会影响后续输出和路由。不能用速度、哈希或显存差异判断回答质量。测试覆盖 16K 输入，未测满上下文。','',
'[首组日志](abba.log) · [补测日志](extra.log) · [逐轮速度及显存](trials.tsv) · [四个提示的逐项计时和输出哈希](cases.tsv) · [精确汇总](comparisons.json) · [GGUF 检查](check-gguf.log) · [分词器检查](tokenizer.log)'])
lines[2:2]=['**在本机上，IQ4_XS 读取 16K 提示更快。** 在 896 MiB 预算下，IQ4_XS 最慢一轮的 PP 也超过了 Q4_K_M 最快一轮，整卡显存峰值低 428 MiB。长提示加 192 个输出的平均耗时从 69.23 秒降至 65.60 秒，不含模型加载。','',
'**生成速度取决于运行状态。** 首组等次数对照 TG 为 27.90 和 27.60，加载少于 10 秒的两组各两轮为 27.05 和 31.27。IQ4_XS 四轮中有两轮同时超过 PP 260 和 TG 30。1280 MiB 另测一轮，命中率升至 55.38%，TG 仅 27.18，暂时优先保留 896 MiB。','',
'两种量化各自在相同参数下的四个样例重复输出一致，跨量化时四项输出哈希均不同。这次未评估质量。','']
Path('README.md').write_text('\n'.join(lines)+'\n')
