"""Render all completed measured comparisons. Never pool data from before the suspend."""
from pathlib import Path
import csv,json,collections,importlib.util
spec=importlib.util.spec_from_file_location('audit','group-audit.py')
audit=importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
sets={group:audit.collect(group,names.split()) for group,names in audit.groups.items()}
assert list(sets)==['core','screen','twin']
normal=sets['core']
short=sets['screen']
all_mtp=sets['twin']
mtps=short+all_mtp
def both(rows):
    a,b=[audit.agg([r for r in rows if (r['arm']=='A')==first]) for first in (True,False)]
    return a,b
def pct(a,b,key):
    return f"{100*(b[key]/a[key]-1):+.2f}%"
def pair(a,b,key):
    return f"{a[key]:.2f} → {b[key]:.2f}"
def pp(a,b,key):
    return f"{b[key]-a[key]:+.2f}"
def case(rows,name):
    return [x for x in rows if x['case']==name]
def total(rows):
    return sum(r['generated'] for r in rows if r['arm']=='A')
def short_rows(rows):
    return [r for r in rows if r['case']!='long16384']
def table_speed(label,rows):
    a,b=both(rows)
    assert len(rows)%2==0
    add(f"| {label} | {total(rows)} | {pair(a,b,'tg')} | {pct(a,b,'tg')} | {pair(a,b,'pp')} | {pct(a,b,'pp')} | {pp(a,b,'hit')} |")
def table_counts(label,rows):
    a,b=both(rows)
    add(f"| {label} | {pair(a,b,'hit')} | {pair(a,b,'weighted')} | {pair(a,b,'share')} | {pair(a,b,'cpu')} | {pair(a,b,'pcie')} | {a['MiB']} → {b['MiB']} |")
def replay(name):
    rows=list(csv.DictReader(open(name+'.decisions.tsv'),delimiter='\t'))
    arms=sorted(set(r['policy'] for r in rows))
    assert len(arms)==2
    def agg(arm):
        group=[r for r in rows if r['policy']==arm]
        def s(k):return sum(int(r[k]) for r in group)
        return 100*s('hits')/(s('hits')+s('cpu')+s('upload'))
    a,b=map(agg,arms)
    return f"{a:.2f}% → {b:.2f}%（{b-a:+.2f} 个百分点）"
def agreement(rows):
    for arm in {r['arm'] for r in rows}:
        for k in audit.keys:
            hashes={r['output'] for r in case(rows,k) if r['arm']==arm}
            if len(hashes)>1:return '同一版本也出现输出差异'
    diff=sum(len({r['output'] for r in case(rows,k)})>1 for k in audit.keys)
    return f'各版本自身重复输出一致，跨版本有 {diff}/4 个样例的输出哈希不同'
def numbers(name,rows):
    a,b=both(rows)
    return f"{name}的 TG 为 {pair(a,b,'tg')} token/s（{pct(a,b,'tg')}），解码期专家命中率为 {a['hit']:.2f}% → {b['hit']:.2f}%（{pp(a,b,'hit')} 个百分点）。"
out=[]
add=out.append
add('# Qwen4-35B-A3B 专家缓存与 CPU 分配对照\n')
add('**模型使用新第一分片和原第二分片。**　'+numbers('正式参数下的单 token 版本',normal)+numbers('内置 MTP 下的双 token 版本',all_mtp)+'\n')
add('两种运行方式分别与同参数的 tg-k-scales 比较。每组上下文容量 131072，专家缓存预算 896 MiB，主模型 Q8_0 KV，8 线程，单并发。只运行私有进程。正式服务和模型文件均未修改。\n')
add('**本机建议优先试用单步版，保持推测解码关闭。** 它在四个提示上都提高了平均生成速度。MTP 两个版本在长提示后分别只剩 [4 MiB](twin-A1.server.log) 和 [6 MiB](twin-C1.server.log) 可用显存。MTP 版本的缓存命中提升更大，但每步上传量从 35.74 MB 增至 52.60 MB，长输入的总耗时增加。此次保留独立构建，不更新服务。\n')
add('## 速度和命中率\n')
add('每格按基线 → 候选排列。TG、PP 单位为 token/s，命中率变化单位为百分点。每个提示输出 192 个 token，按服务端计时将首个输出计入预填充，保留其余 191 个解码步的全部耗时。短提示组是 440、69、69 个输入 token，四提示组还含 16384 个输入 token。\n')
add('| 测试 | 每版输出量 | TG | TG 变化 | PP | PP 变化 | 命中率变化 |')
add('|---|---:|---:|---:|---:|---:|---:|')
table_speed('正式参数，四提示 ABBA',normal)
table_speed('MTP，短提示 ABBA',short)
table_speed('MTP，四提示 BA',all_mtp)
table_speed('MTP，三组短提示合计',short_rows(mtps))
add('\nABBA 表示基线、候选、候选、基线。BA 反向追加了一对包含长提示的测试。最后一行只比较三对测试都覆盖的短提示。各行有重叠，不应再次相加。\n')
add('| 分项 | 正式参数 TG | 变化 | 命中率变化 | MTP TG | 变化 | 命中率变化 | MTP 接受率 % |')
add('|---|---:|---:|---:|---:|---:|---:|---:|')
for k,label in zip(audit.keys,['复制 440','原始问题 69','采样 69','长提示 16384']):
    a,b=both(case(normal,k))
    c,d=both(case(mtps,k))
    add(f"| {label} | {pair(a,b,'tg')} | {pct(a,b,'tg')} | {pp(a,b,'hit')} | {pair(c,d,'tg')} | {pct(c,d,'tg')} | {pp(c,d,'hit')} | {pair(c,d,'accept')} |")
add('\n普通解码每项各两次，MTP 前三项各三次、长提示各一次。各组相邻配对的 TG 变化如下。\n')
for name,g in [('正式参数','core'),('MTP 短提示','screen'),('MTP 四提示','twin')]:
    pairs=[v['change']['tg'] for k,v in json.load(open(g+'.json')).items() if k.startswith('pair')]
    add('- '+name+'为 '+'、'.join(f'{v:+.2f}%' for v in pairs)+'。')
add('\n## 计算分配和实际开销\n')
add('命中率按每层一次查询中不同专家计数。按位置命中率将两个 token 重复选择同一专家的情况计两次。CPU 分担是缺失专家中在主机上执行的比例。权重数据量按 GGUF 布局和实际路由重放计算，单位为每个输出解码步的 MB。显存为整卡采样峰值。\n')
add('| 对照 | 命中率 % | 按位置命中率 % | CPU 分担 % | CPU 权重 MB | PCIe 上传 MB | 显存 MiB |')
add('|---|---:|---:|---:|---:|---:|---:|')
for name,ds in [('正式参数',normal),('MTP 短提示 ABBA',short),('MTP 四提示',all_mtp),('MTP 短提示合计',short_rows(mtps))]:
    table_counts(name,ds)
add('\n在同一条基线路由上分别重放两种缓存策略后，普通解码命中率为 '+replay('core-A3')+'，MTP 四提示为 '+replay('twin-A1')+'。重放只用于缓存计数，不参与计时。MTP 还用服务端日志核对了整个进程中小批次的命中、缺失和 CPU 计数。\n')
add('## 使用上的限制\n')
a,b=both(case(normal,'long16384'))
c,d=both(case(mtps,'long16384'))
add(f"- 这台 6 GiB 显卡在原批量和默认草稿 KV 下无法分配内置 MTP 上下文。MTP 两边均改为批量 512、微批量 64、草稿微批量 8 和 Q4_0 草稿 KV，每次最多草拟 1 个 token。正式参数组关闭 MTP，批量 2048、微批量 512。两个运行方式的差异包含批量变化。")
add(f"- 单个 16384 token 输入从预填充到完成 192 个输出，正式参数的基线与候选平均用时为 {a['seconds']/2:.1f} 秒、{b['seconds']/2:.1f} 秒，MTP 下为 {c['seconds']:.1f} 秒、{d['seconds']:.1f} 秒。该项不含模型加载和 HTTP 开销。")
add('- CPU 与 GPU 的数值路径会改变后续选择。普通解码中'+agreement(normal)+'。MTP 中'+agreement(mtps)+'。这里没有用输出一致性推断质量等价。')
add('- 本轮比较单机实测，样本量有限。不同时间的负载、温度、降频和实际生成内容都会影响结果。单对长提示的变化尤其需要保守解读。')
add('\n## 文件与复查\n')
add('- [测试方法、参数和复现](README.md) · [第一分片张量差异](changed-tensors.txt) · [模型和动态库核验](package-audit.txt) · [内存安全测试](checks.txt)')
add('- [单步独立包](../tg-adaptive-rank/) · [单步补丁](../tg-rank-study/adaptive.patch) · [双步独立包](../tg-adaptive-pair/) · [双步完整补丁](adaptive.patch)')
for g,t,log in [('core','正式参数','core'),('screen','MTP 短提示','pairs'),('twin','MTP 四提示','long-pair')]:
    add(f'- [{t}逐次数据]({g}.tsv) · [汇总]({g}.json) · [路由核对]({g}-accounting.txt) · [实测日志]({log}.log)')
add('\n两个候选均需在各自进程中设置 `LLAMA_MOE_CACHE_ADAPTIVE=1` 才启用新策略。MTP 还需单独启用 `--spec-type draft-mtp` 并使用上述草稿配置。\n')
Path('report.md').write_text('\n'.join(out))
