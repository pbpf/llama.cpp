# Qwen4-35B-A3B 本机专家缓存与任务分配实验

[汇总与结论](report.md) · [代码改动](adaptive.patch) · [候选版目录](../tg-adaptive/) · [逐次测量](measurements.tsv)

## 构建与隔离

本次使用当前服务对应的 7de1119facdc7d8184594929e9182774beaf16c4 和既有优化补丁，在本目录的 reference 中恢复源文件。原工作区和 /opt/llama 里的文件未修改。原源码目录有其他实验，直接链接那个目录的最新目标会混入不同改动。

- A 使用 ../tg-k-scales，正式版与 A 的文件校验见 [release-check.txt](release-check.txt)。独立复原、未加策略的对照包见 ../tg-adaptive-control，[libllama 校验](build-control.log)与部署版一致。
- B 使用 ../tg-adaptive。仅 [llama-moe-cache.cpp](llama-moe-cache.cpp) 有新改动，其他库和服务器沿用 A。编译使用隔离环境，保留本机已有构建目录的编译选项和未改动的目标文件。每轮查验 /proc 中的动态库及进程参数，禁止加载 /opt/llama/lib 或 MATLAB 的 CUDA。
- B 通过环境变量 `LLAMA_MOE_CACHE_ADAPTIVE=1` 开启。关闭时保留原有算法。该实验针对已启用 CPU 分担、每层 256 选 8、未设置额外 admission CRF 门槛的配置。不会自动启用到正式服务。
- 运行时由 [benchmark.py](benchmark.py) 检查正式模型空闲，实验在临时回环端口运行，若检测到正式服务请求加载模型，只终止本轮实验进程。

## 算法

1. 用最近访问计数追踪专家热度，半衰期由 128 缩短到 48 个 token。热度在主机查询时累积，发生替换后仍保留，因而也会影响同进程后续请求。
2. 在单 token 解码、缓存已满、CPU 能处理缺失专家时逐层决策。命中继续交给 GPU。无缺失或只有一个缺失时不上传。缺失数至少为 5 时，将其中最热的一个上传。缺失数 m 为 2 到 4 时，只有最热候选的热度达到待替换专家衰减热度的 0.9 × (5 − m) 倍才上传。余下的缺失专家由 CPU 执行。任何一次合格决策最多上传一个专家。
3. 判据来自[之前的时间线](profile.txt)与本次 8 线程实机筛选。实时决策依据缺失数和热度，未引入计时或温度反馈。命令行 CPU share 两边均为 0.9。开启新策略后，符合条件的层由上述规则决定实际 CPU 比例，其余情况沿用原有分配。这里的一个专家通常包括 gate、up、down 三次数据传输。
4. 不更改权重、量化、KV 格式、上下文、路由器或采样参数。CPU 和 GPU 存在数值路径差异，因此更改执行位置会改变部分 token，进而改变后续路由。

## 筛选和验证

[profile.py](profile.py) 将历史 Nsight Systems 长提示里的路由返回和专家结果传输时间，按层与离线路由配对。[screen.py](screen.py) 和 [search.py](search.py) 先用历史单独启动和连续请求两套路由筛选，再用单独服务短测。候选的选择兼顾四个样例的命中率提升与实测速度。首轮采样诊断有长停顿，录制输入时也有离线模拟负载，这两次只用于提取路由和 token，均不作为正式速度数据。正式测量期间没有并行编译和参数搜索。

正式对照固定 Qwen4-35B-A3B-UD-Q4_K_M、131072 上下文容量、896 MiB 专家缓存、CPU share 0.9、8 线程、8 专家线程、Q8_0 KV、批量 2048、微批量 512、单并发，关闭推测，开启原有直接 DMA 和预取设置。每个独立进程先用相同的 16 token 热身，再依次处理 440、69、69、16384 个输入 token，每组输出 192 个 token。提示词缓存禁用。进程内沿用正常专家缓存状态，跨轮重启进程。[启动脚本](bench.sh) 与 [顺序](trial.sh) 记录参数。

- free 为正常生成，顺序 ABBA，连续运行。
- fixed 为固定输入，顺序 BAAB。[测试专用采样包装](sample-tape.cpp) 先执行真实采样、记录原始选择，再把 [基线 token](record-A.tokens) 作为下一步输入。两个引擎接收相同 token，内部路由仍可能因数值差异而不同。固定输入的返回文本由基线规定，不能用其输出哈希证明质量。
- cool 为单独的正常生成复测，顺序 BAAB。每轮前至少静置 25 秒，然后每 3 秒检查 CPU/GPU 温度，目标 65/54 摄氏度，最多额外等待 39 秒。实际起始温度以 [记录](cooldown.log) 为准。未调整电源、频率、风扇或服务。所有轮次均计入相应组。
- 每轮采集 *runtime.json、*.routes、*.tokens、*.tokens.times 及日志。*.settings.json 是初始设置快照，运行时完整环境请查同名 *.runtime.json。正常生成的包装仅记录，不改采样选择。计时区间来自服务器 timings。总 TG 为总解码步数除以总解码秒数，每 192 个输出包含 191 个解码步，包含停顿。辅助的 step 是 191 个相邻采样时间差的中位数的倒数，时间戳单位为纳秒。p95、worst 是毫秒，over60 是超过 60 毫秒的步数。
- [traces.py](traces.py) 拆出每轮四段解码及热身。[sim.cpp](sim.cpp) 以 ACTUAL 模式编译下直接使用与候选同源的策略代码，分别按 A 和 B 的实际路由重放 86、277、86 个槽位。每个样例统计 191 × 40 × 8 次选择。逻辑权重大小按 GGUF 实际布局算，不是物理内存带宽测量。计时不使用模拟结果。计数核验见 [accounting.txt](accounting.txt)，边界与重复 ID 的随机检查见 [checks.txt](checks.txt)。
- `--route-trace` 两端同时开启，原配置使用 CPU 分担时本来就由主机管理缓存。未向正式端口发送生成请求。

## 复现

在这个目录下运行。需要本地原有 ../build、../source、../tg-k-scales 和模型。复现命令使用新的标签，避免覆盖已有的结果。仅在没有本实验正在运行时执行构建。

```bash
bash build-and-test.sh 7
python3 -B check-release.py
python3 -Bu runtime.py free-A3 free-B3 free-B4 free-A4 > repeat-observe.log &
bash trial.sh free-A3 free-B3 free-B4 free-A4
python3 -B score.py free-A3 free-B3 free-B4 free-A4
```

将标签前缀改为 fixed 即可用已保存的基线序列测固定输入。用 [cool.sh](cool.sh) 替代 trial.sh 并换前缀 cool 可复测降温组。原始结果可能因后台负载、温度及不同输出轨迹出现波动。
