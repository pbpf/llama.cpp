"""Original quality prompts and their reference answers."""
from fractions import Fraction
from math import comb


def long_records():
    rows = [
        '档案说明：报告须以状态为 APPROVED 的记录为准，同一站点取最大 rev；DRAFT 和 REVOKED 均无效。所有 ID 大小写敏感。',
    ]
    special = {
        2: 'key=AX-417 rev=1 state=APPROVED limit=37 owner=Rui',
        128: 'key=AX-417 rev=3 state=APPROVED limit=46 owner=Mei',
        246: 'key=BX-209 rev=4 state=APPROVED limit=72 owner=Wei',
        333: 'key=BX-209 rev=5 state=REVOKED limit=91 owner=Xin',
        389: 'key=AX-417 rev=8 state=DRAFT limit=99 owner=Chen',
    }
    for i in range(400):
        if i in special:
            rows.append(special[i])
            continue
        rows.append(
            f'log {i:04d} key=TT-{1000 + i} rev={1 + i % 8} state=APPROVED '
            f'limit={30 + i % 63} owner=Team{i % 31} sequence={1873*i % 9973} '
            f'observation={"stable" if i % 3 else "needs-review"} checksum={6917*i % 99991:05d}'
        )
    rows.append('查询 AX-417 和 BX-209 各自最终有效的 limit 和 owner，并计算两个 limit 的差（BX 减 AX）。最终只输出一个 JSON 对象，形如 {"AX-417":{"limit":0,"owner":""},"BX-209":{"limit":0,"owner":""},"delta":0}。')
    return '\n'.join(rows)


PROBABILITY = sum(comb(c, 2)*(9-c) for c in (4, 3, 2))
CASES = [
    ('matrix-index', '技术', 'MATLAB 中 A = [1 2 3; 4 5 6]; B = A([1 4 5]); 请给出 B 的元素顺序，并用一句话说明原因。', 'B=[1 5 3]，列主序线性索引。', 512),
    ('probability', '推理', '袋里有 4 个红球、3 个蓝球和 2 个绿球，等概率无放回抽出 3 个。求颜色恰好是“两同一异”的概率，给最简分数并简述计数。', f'{Fraction(PROBABILITY, comb(9, 3))}。同色对计数 30+18+7，样本数 84。', 768),
    ('job-schedule', '推理', '任务 A、B、C、D、E 分别耗时 3、7、6、4、2 分钟。C 等 A，D 等 A 和 B，E 等 C 和 D；其余无依赖，处理器无限。求最短完工时间和一条决定完工时间的关键路径。', '13 分钟，B→D→E。', 512),
    ('conditional', '推理', '某分类任务的阳性率是 1.5%，检测对阳性的检出率为 92%，对阴性的误报率为 4%。已知一次检测报阳性，真实阳性的概率是多少？四舍五入到百分数的小数点后两位。', f'{0.015*0.92/(0.015*0.92+0.985*0.04):.2%}。', 640),
    ('modular', '推理', '计算 17^123 除以 97 的余数。给出一段可复核的计算过程以及整数余数。', f'{pow(17,123,97)}。', 1024),
    ('route', '推理', 'Directed edges (cost): S→A 4, S→B 2, B→A 1, B→C 7, A→C 3, A→T 10, C→T 2, B→T 12. Give the cheapest S-to-T path and its total cost.', 'S→B→A→C→T，8。', 512),
    ('simplex', '推理', '最大化 3x+2y，约束 x+y≤4、2x+y≤5、x≥0、y≥0。给出最优点、最优值，以及激活的约束。', 'x=1，y=3，最优值9，x+y=4 和 2x+y=5。', 768),
    ('euler-stability', '技术', '令 ẋ = -30x，步长 h=0.08 秒。给出前向欧拉、后向欧拉各自的单步放大因子并判断绝对稳定性。再给出前向欧拉使非零初值渐近衰减的全部正步长范围。', '前向 -1.4 不稳定，后向 5/17≈0.29412 稳定，前向范围 0<h<1/15 秒。', 768),
    ('python-alias', '代码', 'What are the three exact printed lines in Python 3? Explain the result in at most two sentences.\n\ndef f(x, acc=[]):\n    acc.append(x)\n    return acc\na = f(1)\nb = f(2)\nc = f(3, [])\na[:] = a[::-1]\nprint(a)\nprint(b)\nprint(c)', '[2, 1]、[2, 1]、[3]。a、b 共用默认列表，c 独立。', 640),
    ('sql-null', '代码', '已知 U(id) 有 1、2、3。O(uid, score) 有 (1,5)、(1,NULL)、(2,NULL)、(4,9)。SQL：SELECT U.id, COUNT(*), COUNT(O.score), SUM(O.score) FROM U LEFT JOIN O ON U.id=O.uid GROUP BY U.id ORDER BY U.id; 列出三行结果，用 NULL 表示空值。', '(1,2,1,5)、(2,1,0,NULL)、(3,1,0,NULL)。', 768),
    ('interval-code', '代码', 'Write a Python function merge_half_open(intervals) for unsorted nonempty half-open integer intervals [lo, hi). Return a sorted list of tuples, merge overlaps and duplicates, preserve touching endpoints as separate intervals, and do not mutate the input. Give only the function code. Empty input is valid.', '`sorted(intervals)`后，与结果最后项比较，严格 `lo < last_hi` 才合并，右端 max。空输入返回 []，不修改输入。', 1024),
    ('bfs-code', '代码', '用 Python 写函数 min_hops(graph, source, target)，graph 是无权有向图的 dict 邻接表。缺失键表示没有出边，可能有环，无法到达返回 -1，起点与终点相同返回 0。只给代码。', 'BFS，起点距离0，访问集合，graph.get 节点缺失处理，不可达返回 -1。', 896),
    ('json-sum', '遵循与事实', '雨量记录为 A=13、B=20、C=7、D=20、E=0。只输出一个合法 JSON 对象，恰好两个键 total 和 max_stations。total 为总量整数，max_stations 为量最大的所有站名，按字母升序。不要 Markdown。', {'total':60,'max_stations':['B','D']}, 384),
    ('missing-evidence', '遵循与事实', '只依据下列记录回答。09:00 泵速由 20 调到 25。09:02 流量从 30 升至 38。09:03 温度传感器离线，缺失后续读数。问：流量变化、09:04温度、泵速变化是否已被证实是唯一原因？严格按三行回答，分别使用“流量”“温度”“因果”开头。', '流量从30增至38，或增加8。温度09:04未知。唯一因果无法证实。三行，各指定开头。', 512),
    ('translate', '遵循与事实', '把下面中文译成英文，保留“暂定”和“未批准”的语气，只给译文。\n本次评审暂定于周四下午三点举行。修订稿须在周三中午前提交；附件中的数据尚未获准对外发布。', '暂定周四 3 p.m.、周三 noon 前提交修订稿、附件数据尚未批准公开、只给英文译文。', 512),
    ('table-constraint', '遵循与事实', 'Teams and tickets: Alpha opened 14 and closed 11, Beta opened 9 and closed 12, Gamma opened 10 and closed 10. Write a plain-text CSV with header team,net and one row per team. Net = opened minus closed. Sort by descending net. Output only the CSV with no fences.', 'team,net\nAlpha,3\nGamma,0\nBeta,-3', 384),
    ('quotation', '遵循与事实', '客户手册仅写道：“电池在 20°C 测试时可运行至多 8 小时。生产批次会影响充电时间。” 请面向客服给出两句话，分别说明可引用的续航条件和手册能否给出 -10°C 的续航下限。', '20°C测试、至多8小时。手册未给出−10°C续航下限。两句话。', 512),
    ('rewrite-email', '写作', '给现场同事写一封中文短邮件。内容：周五演示从 14:30 改到 16:00，地点还是 B201，四位讲者请周四 18:00 前把最终 PDF 回邮。语气直接、礼貌，不加不存在的原因或要求。给主题和正文。', '主题+正文，四个时间/地点与动作要点准确，语气中性，无虚构原因。', 640),
    ('synthesis', '写作', '把这段含糊的话改成适合工程交接的三条清单，保留限制和风险。资料：当前脚本校验输入文件行数，但不验证单位。模拟输出已用两组工况对过，极端工况尚未比较。下个版本要加单位检查和极端工况对照，两项完成前产物只供内部试用。不要补充承诺或时间。', '三条，输入校验与单位缺口、两工况和极端未验证、两项任务完成前内部试用。', 640),
    ('long-records', '长上下文', long_records(), {'AX-417':{'limit':46,'owner':'Mei'},'BX-209':{'limit':72,'owner':'Wei'},'delta':26}, 1024),
]

SAMPLED = {'probability', 'conditional', 'euler-stability', 'bfs-code', 'missing-evidence', 'rewrite-email'}
