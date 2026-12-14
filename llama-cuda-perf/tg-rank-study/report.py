"""Rebuild the Markdown tables from captured timings. All trials have equal output length."""
from score import *
if __name__=='__main__':
    raw=json.loads(Path('outcome.json').read_text())
    rows=[]
    for key in ['copy','original','sampling','long16384','all']:
        policy=raw['free-'+key]
        a,b,d=policy['A'],policy['B'],policy['change']
        rows.append(f"| {key} | {a['tg']:.2f} | {b['tg']:.2f} | {d['tg']:+.2f}% | {d['hits']:+.2f} |")
    Path('report.md').write_text("""# 原第一分片下的单 token 路由位置加权实验

[请先看更新后的 Qwen4 测试](../tg-rank-new/report.md)。本页是更换模型前的实验存档，不参与新分片下的结果汇总。

下面仅列出已经完成的正常生成 ABBA。固定输入测试期间用户要求更换模型，因而在首轮中途停止了私有进程。该未完成的轮次不作计时或输出一致性证据。每次新进程热身后连续生成四段，每段 192 个 token，其中 191 步计入 TG。上下文容量 131072，专家缓存 896 MiB，推测解码关闭。

| 提示 | 基线 TG | 位置加权 TG | TG 变化 | 命中率变化（百分点） |
|---|---:|---:|---:|---:|
"""+'\n'.join(rows)+"""

[测试方法](README.md) · [逐次记录](measurements.tsv) · [日志](trial.log) · [构建校验](release-check.txt)
""")
