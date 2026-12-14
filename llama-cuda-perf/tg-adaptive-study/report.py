"""Rebuild the Markdown tables from captured timings. All trials have equal output length."""
from score import *
if __name__!='__main__':exit()
results=json.loads(Path('outcome.json').read_text())
raw=list(csv.DictReader(Path('measurements.tsv').open(),delimiter='\t'))
assert len(raw)==len(runs)*4
data=read_runs()
rank=here.name=='tg-rank-study'
normal='free' if rank else 'normal'
arms=['free','fixed'] if rank else ['free','cool','normal','fixed']
labels={'normal':'正常生成合计','free':'正常生成 ABBA','fixed':'固定输入 BAAB','cool':'降温后正常生成 BAAB'}
lines=[]
add=lines.append
def info(method,case='all'):
    r=results[method+'-'+case]
    return r['A'],r['B'],r['change']
def subset(method,arm):
    return [r for r in raw if (r['mode']==method or method=='normal' and r['mode']!='fixed') and r['arm']==arm]
def paired(rows):
    return sum(data[r['run']][r['case']]['timings']['predicted_n']-1 for r in rows)*1000/sum(data[r['run']][r['case']]['timings']['predicted_ms'] for r in rows)
def delta(result):
    return f"{result:+.2f}%"
def item(x):
    return f"{x:.2f}"
def vals(r,s,k):
    return f"{item(r[k])} → {item(s[k])}"
add('# '+('路由位置加权版' if rank else '热度与缺失数调度版')+'的实机对照\n')
add('测试使用本机 Qwen4-35B-A3B-text-think、131072 上下文容量、896 MiB 专家缓存。A 是与已安装版本逐文件比对的 tg-k-scales，B 为本轮独立构建，使用 `LLAMA_MOE_CACHE_ADAPTIVE=1`。正式服务没有参与推理。\n')
a,b,d=info(normal)
f,g,h=info('fixed')
add(f"正常生成的总 TG 为 **{vals(a,b,'tg')} token/s（{delta(d['tg'])}）**，命中率为 {a['hits']:.2f}% → {b['hits']:.2f}%（{d['hits']:+.2f} 个百分点）。固定下一步输入时，TG 为 {vals(f,g,'tg')} token/s（{delta(h['tg'])}）。两种测试单独计算。\n")
add('## 实测速度\n')
add('每轮热身 16 个 token，随后四个提示各生成 192 个 token。TG 和 PP 的单位均为 token/s。按服务器口径，每个样例首个输出由预填充产生，TG 使用其余 191 步除以解码耗时。各组按总步数和总时间汇总，包括所有慢步。PP 加权结果主要受 16384 token 的长提示影响。每组两对测试，配对按标签 1、2 对应。\n')
add('| 测试 | 每版输出量 | TG 基线 → 候选 | TG 变化 | PP 基线 → 候选 | PP 变化 | 第 1 对 TG | 第 2 对 TG |')
add('|---|---:|---:|---:|---:|---:|---:|---:|')
for k in arms:
    a,b,d=info(k)
    aa,bb=[subset(k,x) for x in 'AB']
    for x,ds in zip([a,b],[aa,bb]):
        assert abs(x['tg']-paired(ds))<1e-3
    pairs=[]
    for j in ('1','2'):
        def sub(ds):
            return paired([r for r in ds if r['run'].endswith(j)])
        pairs.append(delta((sub(bb)/sub(aa)-1)*100) if k!='normal' else '—')
    add(f"| {labels[k]} | {len(aa)*192} | {vals(a,b,'tg')} | {delta(d['tg'])} | {vals(a,b,'pp')} | {delta(d['pp'])} | {' | '.join(pairs)} |")
if not rank:
    add('\n降温组与连续组均为正常生成。合计行覆盖这两组的全部记录。静置间隔中做过一次约 5 秒的离线筛选，未与推理重叠。实际起始温度见 [降温记录](cooldown.log)。')
add('\n| 输入 | 正常 TG 基线 → 候选 | TG 变化 | 正常命中率变化 | 固定 TG 基线 → 候选 | TG 变化 | 固定命中率变化 |')
add('|---|---:|---:|---:|---:|---:|---:|')
for name,x in zip(('复制 440','原始问题 69','采样 69','长提示 16384'),cases):
    a,b,d=info(normal,x)
    f,g,h=info('fixed',x)
    add(f"| {name} | {vals(a,b,'tg')} | {delta(d['tg'])} | {d['hits']:+.2f} pp | {vals(f,g,'tg')} | {delta(h['tg'])} | {h['hits']:+.2f} pp |")
add('\n小写 pp 表示百分点。两版都记录路由和采样时间，推理时未开 Nsight。固定输入的逐步选择先按真实采样器记录，再将基线 token 作为下一个输入，数值差异仍会影响路由。\n')
add('## 缓存与传输\n')
add('用实际路由逐层重放相同的缓存管理代码。每次解码包含 40 层，每层 8 个专家，每个样例统计首个输出之后的 191 步。表中的权重数据量按模型布局计算，每步以十进制 MB 为单位。CPU 列表示交给 CPU 计算的专家权重，PCIe 列表示送入显存的专家权重，均未测量总线物理带宽。\n')
add('| 测试 | 命中率 % | CPU MB | PCIe MB | 上传专家数 | 缺失中交给 CPU 的占比 % |')
add('|---|---:|---:|---:|---:|---:|')
def traffic_row(k,a,b):
    def ratio(x):return 100*(1-x['fills']/(320*(1-x['hits']/100)))
    add('| '+k+' | '+' | '.join([vals(a,b,i) for i in ('hits','cpu_MB','pcie_MB','fills')]+[item(ratio(a))+' → '+item(ratio(b))])+' |')
for k in (normal,'fixed'):
    traffic_row(labels[k],*info(k)[:2])
for name,x in [('同路由回放，连续请求','series'),('同路由回放，独立请求','separate')]:
    a,b=[dict(zip(['hits','cpu_MB','pcie_MB','cost','fills'],map(float,row.split()[-5:]))) for row in Path(x+'.final').read_text().splitlines()]
    for x in (a,b):
        x['hits']=round(x['hits']*244480/100)*100/244480
    traffic_row(name,a,b)
add('\n前两行使用各版本实际触发的路由。后两行让两种策略处理完全相同的历史路由，仅用于分离策略效应，不包含速度测量。两版启动参数 CPU share 都为 0.9。候选在已满缓存的单步解码按层动态覆盖该比例，预填充沿用原分配，热度历史仍会随新衰减参数改变。\n')
decision={(r['arm'],int(r['misses'])):float(r['upload_percent']) for r in csv.DictReader(Path('series-decisions.tsv').open(),delimiter='\t')}
add('同一组连续请求路由上，每层触发上传的比例如下。缓存状态不同会改变各档的样本数。详见[连续请求逐档计数](series-decisions.tsv)与[独立请求逐档计数](separate-decisions.tsv)。\n')
add('| 单层缺失数 | '+' | '.join(map(str,range(1,9)))+' |')
add('|---|'+'---:|'*8)
for arm in 'AB':
    add('| '+arm+' | '+' | '.join(f'{decision[arm,i]:.1f}%' for i in range(1,9))+' |')
add('')
add('## 波动和输出\n')
add('| 测试 | 相邻采样超过 60 ms 的步数 A / B | 单步最久 ms A / B | 实测峰值显存 MiB A / B |')
add('|---|---:|---:|---:|')
for k in arms:
    def col(field,fn):
        return ' / '.join(f"{fn(float(r[field]) for r in subset(k,x)):.1f}" if field=='worst' else str(int(fn(float(r[field]) for r in subset(k,x)))) for x in 'AB')
    add(f"| {labels[k]} | {col('over60',sum)} | {col('worst',max)} | {col('MiB',max)} |")
add('\nCPU 温度和降频计数在测量期间有波动。运行次数有限，单次高速或慢步不足以确定原因。显存为整卡采样峰值。\n')
for x in 'AB':
    ds=subset(normal,x)
    same=sum(len({r['sha256'] for r in ds if r['case']==c})==1 for c in cases)
    assert same==4
changed=sum(info1['sha256']!=info2['sha256'] for info1,info2 in zip(subset(normal,'A')[:4],subset(normal,'B')[:4]))
agree=[sum(int(r['matches']) for r in subset('fixed','B') if r['run'].endswith(i)) for i in ('1','2')]
add(f'正常生成时，各版本自身重复运行的输出哈希一致，版本间有 {changed}/4 个样例不同。两次固定输入对照中，候选实际采样选择与基线相同的数量为 {agree[0]}/768 和 {agree[1]}/768。该数字用于检查数值路径变化，不能据此断言文本质量相同。\n')
add('[构建与测试方法](README.md) · [源码补丁](adaptive.patch) · [逐次测量](measurements.tsv) · [运行日志](trial.log) · [汇总 JSON](outcome.json) · [运行核验](validation.txt) · [编译产物校验](release-check.txt)\n')
if not rank:add('[后续的路由位置加权实验](../tg-rank-study/report.md)\n')
Path('report.md').write_text('\n'.join(lines))
