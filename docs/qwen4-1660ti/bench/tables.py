"""Regenerate report tables from measured data. Only reads local records."""
import json,sys,statistics,csv,math
from pathlib import Path
from summarize import summary,agg,D,L

def read(name):
    row=summary(L/(name+'.json'))
    assert row
    return row


def group(rows):
    stats=dict(zip('n pp tg ppl pph tgl tgh peak both'.split(),agg(rows)))
    stats.update(load=statistics.mean(x['load']for x in rows),pppass=sum(16384000/x['pp_ms']>330 for x in rows),
                 tgpass=sum(191000/x['tg_ms']>39 for x in rows),wall=statistics.mean((x['pp_ms']+x['tg_ms'])/1000 for x in rows),
                 throttle=statistics.mean(x['throttle_ms']/1000 for x in rows),avg_hit=statistics.mean(float(x['hit'])for x in rows))
    return stats

def table(groups,order):
    print('| 版本 | PP 汇总（范围） | TG 汇总（范围） | PP 过线 | TG 过线 | 双过线 | 16K 平均耗时 | 整卡峰值 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for name,key in order:
        print(('| '+name+' | {pp:.2f}（{ppl:.2f}–{pph:.2f}） | {tg:.2f}（{tgl:.2f}–{tgh:.2f}） | {pppass}/{n} | {tgpass}/{n} | {both}/{n} | {wall:.2f} s | {peak} MiB |').format(**groups[key]))

def delta(f,ref):
    return '，'.join(f'{what} {(f[k]/ref[k]-1)*100:+.2f}%' for what,k in [('PP','pp'),('TG','tg'),('总耗时','wall')])

def main():
    main={x:group([read(f'r{i}{x}') for i in range(1,6)]) for x in 'ABF'}
    table(main,[('当前安装版','A'),('v1.2.0 原版','B'),('v1.2.0 融合版','F')])
    print()
    print('相对当前安装版，融合版'+delta(main['F'],main['A'])+'。相对原版，融合版'+delta(main['F'],main['B'])+'。')
    print('平均每次进程存活期间的 CPU 封装热限频累计增量依次为 '+ '、'.join(f"{v['throttle']:.2f}" for v in main.values())+' 秒。')
    print()
    if not (D/'fixed.tsv').exists():return
    print('| 固定续写版本 | PP | TG | 16K 实际采样与参考一致 | 全部实际采样与参考一致 | 步间 P50 / P95 |')
    print('|---|---:|---:|---:|---:|---:|')
    for r in csv.DictReader((D/'fixed.tsv').open(),delimiter='\t'):
        assert int(r['matched_outputs'])==4
        print('| %s | %.2f | %.2f | %s/192 | %s/768 | %.2f / %.2f ms |'%({'fixedA':'当前安装版','fixedB':'v1.2.0 原版','fixedF':'融合版'}[r['label']],float(r['pp']),float(r['tg']),r['match16k'],r['match768'],float(r['p50']),float(r['p95'])))
    if not (D/'vision-comparison.tsv').exists():return
    print()
    fv={x:group([read(f'r{i}{x}')for i in range(6,9)])for x in 'FV'}
    table(fv,[('融合版纯文本','F'),('融合版开启视觉','V')])
    print()
    print('开启视觉后，'+delta(fv['V'],fv['F'])+'。')
    print('每次从启动到健康检查就绪的平均时间从 %.2f 秒变为 %.2f 秒。'%(fv['F']['load'],fv['V']['load']))
    print()
    for i in range(6,9):
        print('第',i-5,'组',delta(group([read(f'r{i}V')]),group([read(f'r{i}F')])))
    if (D/'vision.json').exists():
        v=json.loads((D/'vision.json').read_text())
        print('视觉测试峰值 MiB',v['peak_mib'])
        for chk in v['checks']:
            t=chk['timings']
            print(chk['case'],chk['pass'],t['prompt_n'],t['predicted_n'],t['prompt_ms'],chk['seconds'],chk['answer'][:200])
if __name__=='__main__':
    main()
