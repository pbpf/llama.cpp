from pathlib import Path
import json,statistics
from audit import audit
from blind import pairs,key,plan
from mark import grades
from check_format import check
names="矩阵索引 两同一异概率 关键路径 条件概率 模幂运算 最短路径 线性规划 欧拉法稳定性 Python引用 SQL空值 合并半开区间 最少跳数 降雨统计JSON 缺失信息与因果 英文翻译 纯文本CSV 手册引用 改期邮件 工程交接 长档案检索".split()
display=dict(zip([x['case'] for x in plan],names))
groups={'preset':'开启思考，温度 0.7','direct':'关闭思考，温度 0'}
models=['Q4_K_M','IQ4_XS']
rating=['未通过','仅核心','完整']
def mapped():
    marks=grades()
    assert len(marks)==len(plan)
    rows=[]
    for i,t,a,b in pairs():
        g=marks[i]
        by_model={}
        note=g['note']
        for letter,ans in zip('AB',[a,b]):
            m=ans['variant']
            note=note.replace('['+letter+']',m)
            fmt=check(t,ans)
            if g[letter]==2:
                assert fmt in {None,'ok'} and ans['content'] and ans['finish']=='stop',i
            by_model[m]={**ans,'score':g[letter],'format':fmt}
        rows.append(dict(i=i,case=t['case'],title=display[t['case']],mode=t['mode'],note=note,answers=by_model))
    return rows
def inline(x):return str(x).replace('|','\\|').replace('\n',' / ')
def report(rows):
    score=['# Qwen4-35B-A3B 在 GTX 1660 Ti 上的生成质量对比','',
           Path('conclusions.md').read_text().strip() if Path('conclusions.md').exists() else '',
           '','## 配对结果','','|设置|口径|Q4_K_M|IQ4_XS|两版均过|仅 Q4_K_M 过|仅 IQ4_XS 过|两版均未过|','|---|---|---:|---:|---:|---:|---:|---:|']
    for mode,group in groups.items():
        subset=[r for r in rows if r['mode']==mode]
        for level,title in [(1,'核心正确'),(2,'完整通过')]:
            ok=[tuple(x['answers'][m]['score']>=level for m in models) for x in subset]
            cells=[group,title]+[f'{sum(o[i] for o in ok)}/{len(ok)}' for i in range(2)]+[ok.count(t) for t in [(1,1),(1,0),(0,1),(0,0)]]
            score.append('| '+' | '.join(map(str,cells))+' |')
    score.extend(['','完整通过要求结论正确、解释无实质性错误且遵守格式和内容要求。“仅核心”指主要结论正确，但未达到完整标准。关闭思考组重复了主测中的 12 道题，两组不合并计算。','',
                  '## 逐题核对',''])
    doc=['# 逐题最终回答','', '保留两版最终回复的正文与格式，省略内部思考和首尾空白。长档案的完整 400 条记录见 [plan.json](plan.json)。','']
    for mode,group in groups.items():
        score+=['### '+group,'','|题目|Q4_K_M|IQ4_XS|核对说明|','|---|---|---|---|']
        for row in rows:
            if row['mode']!=mode:continue
            i=row['i']; p=plan[i-1]; ans=row['answers']
            label=str(i)+' '+row['title']
            score.append('| '+' | '.join([f'[{label}](answers.md#q{i})']+[rating[ans[m]['score']] for m in models]+[inline(row['note'])])+' |')
            question=p['body']['messages'][0]['content']
            if len(question)>5000:question=question.splitlines()[0]+'\n… 此处省略 400 条记录 …\n'+question.splitlines()[-1]
            ref=p['reference'] if type(p['reference'])==str else json.dumps(p['reference'],ensure_ascii=False)
            doc.extend([f'<a id="q{i}"></a>', '',f'## {label} · {group}','','~~~~text',question,'~~~~','','参考答案','','~~~~text',ref,'~~~~','',row['note'],''])
            for m in models:
                doc.extend([f'### {m} · '+rating[ans[m]['score']],'','~~~~text',ans[m]['content'],'~~~~',''])
        score.append('')
    score+=['## 回复长度与完整性','','|设置|版本|自然停止|非空最终答复|生成 token 中位数|最终正文字符数中位数|','|---|---|---:|---:|---:|---:|']
    for mode,group in groups.items():
        for m in models:
            r=[row['answers'][m] for row in rows if row['mode']==mode]
            v=[group,m,str(sum(x['finish']=='stop' for x in r))+'/'+str(len(r)),str(sum(bool(x['content']) for x in r))+'/'+str(len(r)),statistics.median(x['completion_tokens'] for x in r),statistics.median(len(x['content']) for x in r)]
            score.append('| '+' | '.join(map(str,v))+' |')
    n=rows[19]['answers'][models[0]]['prompt_tokens']
    score.extend(['','生成 token 包括思考和正文。最终正文按字符数统计。长度不直接参与评分。','',
                  '## 测试方法与边界','',
                  '- 2026-12-14，本机 GTX 1660 Ti 6 GiB。使用当前安装的 `/opt/llama/bin/llama-server` 和相同的运行库，串行启动两个独立回环端口进程。Q4_K_M 来自 `/opt/llama/models`，IQ4_XS 来自 `/home/benchmark/Download`。各用自己的两片 GGUF。',
                  '- 两边均为 131072 上下文、2048 批量、512 微批量、896 MiB 专家缓存、Q8_0 KV、单并发、8 线程、poll 1、GPU 采样、关闭投机解码。仅测单轮纯文本，不附带工具。逐题核对请求哈希与输入 token 数，禁用提示复用。',
                  '- 主测采用日常思考模式，温度 0.7，top_k 20，top_p 0.95，固定 seed 17。对照同时关闭思考并把温度设为 0，seed 42。对照中的两个改动无法单独归因。生成上限均为 16384 token，无额外思考预算。',
                  f'- 20 道本地自拟题，含一道 {n:,} token 的长档案检索。先固定参考答案，按题随机交换两版左右位置，依据[评分规则](rubric.md)评阅最终答复，记录得分后还原量化名。代码测试按整道题计分。',
                  '- 同一道题在每种设置下只生成一次。有限样本不能证明两版等效，也无法覆盖复杂项目、多轮工具调用、创作类长文或接近 131072 token 的对话。','',
                  '## 可核查材料','',
                  '[完整回答](answers.md) · [题目、参考答案和请求](plan.json) · [评分数据](results.json) · [代码测试](code-by-model.txt) · [Q4_K_M 运行参数](qk.runtime.json) · [IQ4_XS 运行参数](iq.runtime.json) · [前次速度实测](../iq4-xs-ab/README.md)',''])
    Path('README.md').write_text('\n'.join(score))
    Path('answers.md').write_text('\n'.join(doc))
    Path('results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
if __name__=='__main__':
    audit()
    report(mapped())
