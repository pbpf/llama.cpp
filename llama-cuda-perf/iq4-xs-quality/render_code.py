from blind import pairs
from pathlib import Path
labels={i:{k:r['variant'] for k,r in zip("AB",[a,b])} for i,t,a,b in pairs()}
notes=['主测题号 11、12，关闭思考对照题号 27、28。对应题目为区间合并和最短跳数。','标准测试 = 6 或 7 个边界用例 + 各 200 个固定种子随机用例。','评阅后向两版追加了同一个列表输入测试。输出的各元素须为元组。','']
for line in open('code-results.txt'):
    n,k,msg=line.strip().split(' ',2)
    notes.append(f'{n} {labels[int(n)][k]:8} {msg}')
Path('code-by-model.txt').write_text('\n'.join(notes)+'\n')
