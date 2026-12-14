"""Independent check with no hooks and no router trace."""
from score import *
data=read_runs()
base=json.loads(Path('free-A1.runtime.json').read_text())
jobs='plain-B1 plain-A1 plain-A2 plain-B2'.split()
rows=[]
for run in jobs+runs[:4]:
    arm=run.split('-')[1][0]
    pkg='tg-k-scales' if arm=='A' else 'tg-adaptive-rank'
    binary=lab/pkg/'bin/llama-server'
    meta=json.loads(Path(run+'.runtime.json').read_text())
    assert cmd_no_port(meta['command'])==cmd_no_port(base['command'])
    assert meta['command'][0]==str(binary)
    libs=meta['libs']
    assert str(lab/pkg/'lib/libllama.so.1.1.1') in libs
    assert all('/opt/llama/lib' not in l and '/opt/MATLAB/' not in l for l in libs)
    if run.startswith('plain'):
        expected=prod_tuning.copy()
        if arm=='B': expected['LLAMA_MOE_CACHE_ADAPTIVE']='1'
        assert meta['env']==expected,(meta['env'],expected)
        assert not any('sample-tape' in l for l in libs)
    assert list(data[run])==cases
    for j,case in enumerate(cases):
        record=data[run][case]
        t=record['timings']
        assert t['prompt_n']==[440,69,69,16384][j] and t['predicted_n']==192
        assert t['cache_n']==0 and not t.get('draft_n',0)
        same=record['output_sha256']==data['free-'+arm+'1'][case]['output_sha256']
        rows.append(dict(run=run,arm=arm,case=case,steps=t['predicted_n']-1,ms=t['predicted_ms'],tg=t['predicted_per_second'],prompts=t['prompt_n'],pp_ms=t['prompt_ms'],pp=t['prompt_per_second'],same_output_as_traced=same,MiB=record['gpu_mib']))
with open('plain.tsv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t')
    w.writeheader()
    w.writerows(rows)
lines=['# 关闭采样记录和路由跟踪的复测','','[主实验报告](report.md) · [复测原始数据](plain.tsv) · [运行日志](plain.log) · [复测脚本](plain.sh)','',
       '使用与主实验一样的四个提示、896 MiB 缓存和 131072 上下文容量。独立进程按 BAAB 顺序运行，移除采样包装和路由跟踪。仅在 B 中启用位置加权策略。两边的命令行、加载的库及环境变量均已核对。所有输出均自由生成，含慢步。','','| 测试 | A TG | B TG | TG 变化 | A PP | B PP | PP 变化 |','|---|---:|---:|---:|---:|---:|---:|']
def metrics(group):
    def sumfield(k):return sum(r[k] for r in group)
    return 1000*sumfield('steps')/sumfield('ms'),1000*sumfield('prompts')/sumfield('pp_ms')
def row(name,group):
    (a,ap),(b,bp)=[metrics([r for r in group if r['arm']==arm]) for arm in 'AB']
    lines.append(f'| {name} | {a:.2f} | {b:.2f} | {(b/a-1)*100:+.2f}% | {ap:.2f} | {bp:.2f} | {(bp/ap-1)*100:+.2f}% |')
plain=[r for r in rows if r['run'].startswith('plain-')]
for i in '12':row('复测第 '+i+' 对',[r for r in plain if r['run'].endswith(i)])
row('复测 BAAB',plain)
row('主实验正常生成 ABBA',[r for r in rows if r not in plain])
row('两组正常生成合计',rows)
for case in cases:row('两组合计 '+case,[r for r in rows if r['case']==case])
lines.extend(['',f"速度单位为 token/s。合计按总解码步数和总解码耗时计算 TG，首个输出计入预填充。复测 16 条输出中，{sum(r['same_output_as_traced'] for r in plain)} 条的哈希与同版本开启跟踪时相同。关闭跟踪后没有直接记录命中率。两组合计未纳入固定输入数据。",''])
Path('plain.md').write_text('\n'.join(lines))
print(Path('plain.md').read_text())
