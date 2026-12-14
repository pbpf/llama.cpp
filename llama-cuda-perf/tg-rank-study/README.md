# Qwen4-35B-A3B 的路由位置加权与 CPU 分担

[数据报告](report.md) · [独立包](../tg-adaptive-rank/) · [补丁](adaptive.patch) · [完整源文件](llama-moe-cache.cpp) · [原始测量](measurements.tsv) · [第一版实验](../tg-adaptive-study/report.md)

## 改动

本机为 i7-9750H 和 6 GiB GTX 1660 Ti。基线使用 896 MiB 专家缓存，缺失专家原来按 0.9 比例交给 CPU，余数跨步累计。命中专家一直在 GPU 计算。

[第一轮实验](../tg-adaptive-study/README.md) 发现，单层缺失较少时，上传专家给 PCIe 带来的开销容易超过节省的 CPU 时间。将专家热度半衰期缩短到 48 个 token 并按缺失数分配工作能提高命中，但也增加传输量。随后对两套历史路由统计 [下一个 token 的复用率](../tg-adaptive-study/reuse.txt)。按路由返回的先后，第一位约为 62%，末位约为 25%。新策略在选择要上传的缺失专家时加上位置信息。使用 [离线筛选](../tg-adaptive-study/rank-screen.txt) 平衡专家命中、传输量和预测延迟，参数在新一轮实机对照前确定。

- 只对 CPU 分担比例在 0 和 1 之间、每层 256 选 8、没有自定义最低准入热度的主机缓存启用。独立包默认关闭，需在其进程环境设置 `LLAMA_MOE_CACHE_ADAPTIVE=1`。候选没有部署到服务。
- 主机热度按 16 个 token 半衰期衰减，包含预填充阶段的历史。缓存满后的单 token 解码若有至少 8 个临时零槽，则使用新规则。其他阶段的分配沿用基线，包括原比例的余数累积。
- 当前步对缺失专家按热度乘以位置系数打分。第一个位置系数为 2，最后一个位置为 1，中间线性插值，系数不写回热度。按原有频率分级 LRU 确定待淘汰的专家，计算其衰减热度。
- 缺失数 m 小于 2 时不上传。m 为 2 至 4 时，最高分达到待淘汰热度的 2.4 × (5 − m) 倍才上传。m 为 5 至 8 时，门槛改为 0.825 倍。每层每步最多上传一个，其余缺失专家交给 CPU。这是按路由实时变化的分配规则，未引入在线计时、温度或硬件计数器反馈。
- 单步有足够的零槽时可直接为每个不同的 CPU 专家分配独立零槽，省去跨 token 的冲突扫描。选择上传对象只需一次遍历，省去对缺失专家的排序。
- 未更改专家集合、路由权重、采样器、量化、CUDA 算子和模型。CPU 与 GPU 数值差异可能使后续路由和生成内容发生分歧。在其他硬件、模型或参数下需要重新评估。

## 对照和验证

基线和候选用不同目录。基线 [tg-k-scales](../tg-k-scales/) 与已部署的可执行文件和动态库逐文件匹配。独立重编的[对照库](../tg-adaptive-study/build-control.log)与部署版 SHA-256 一致。候选包仅替换 libllama，沿用经过校验的 CUDA 和 CPU 后端。基于 7de1119 和部署补丁复原的源代码在 [reference](../tg-adaptive-study/reference/) 中。构建工具复用本机原有编译选项及无关目标文件。所有新目标写入独立目录。原始 source 目录和正式安装均未修改。编译和推理隔离 /opt/llama/lib 与 MATLAB 目录。运行时读取私有进程的命令行和动态库映射，见 [实际参数示例](free-B1.runtime.json) 和 [校验结果](release-check.txt)。

全程只使用 Qwen4-35B-A3B-text-think，对照参数与 [前一轮](../tg-adaptive-study/README.md) 一致。使用 131072 上下文容量、896 MiB、CPU share 0.9、8 线程、8 个专家线程、Q8_0 KV、2048 批量、512 微批量、单并发、无推测解码，保持原来的直接 DMA、预取和融合设置。私有端口独立运行，测试前和运行期间检查 8081 的模型状态。若正式服务请求加载模型，监测脚本会停止本次实验进程。

- 本目录的旧模型正常生成按 ABBA。固定输入测量在更换第一分片时中止。每轮重新启动私有服务，热身 16 个 token，然后连续运行复制、原始问题、采样和长提示。输入分别为 440、69、69、16384 个 token，每个输出 192 个 token。每个样例的种子和温度固定，禁用提示缓存，忽略提前停止。
- 两边都开启路由记录和 [采样记录](sample-tape.cpp)。正常模式让采样结果直接通过。固定输入模式记录真实选择后返回基线序列的下一个 token。计时均取服务器实际耗时。命中与权重流量从对应的真实路由重放得到，速度与模拟估算分开。
- [策略测试](check-policy.cpp) 覆盖缓存槽映射、重复 ID、不同容量和全命中，启用 ASan 及 UBSan。[回放核对](verify-replay.py) 对照参考模拟与实际候选的逐层决策计数。结果见 [checks.txt](checks.txt) 及 [accounting.txt](accounting.txt)。
- [逐次记录](measurements.tsv) 的 step 为相邻输出采样时间差中位数的倒数，p95 和 worst 单位毫秒，over60 为超过 60 毫秒的步数。matches 只有在固定输入时用于下一 token 选择一致性分析。throttle_counter_change 是整轮 CPU 封装降频次数计数器增量，每轮四行共用同一个数值。

## 本机复现

需要本地原有 build、tg-k-scales、tg-adaptive-study、tg-adaptive-control 及模型。下面的命令使用新标签并保留原始记录。不要在该候选仍运行时重新生成它。

```bash
bash prepare.sh
python3 -Bu runtime.py free-A3 free-B3 free-B4 free-A4 > repeat-observe.log &
bash trial.sh free-A3 free-B3 free-B4 free-A4
python3 -B score.py free-A3 free-B3 free-B4 free-A4
```

将前缀换为 fixed 即可使用同一份 record-A.tokens 复测固定输入。已完成的正常生成数据通过 `python3 -B score.py` 和 `python3 -B report.py` 重新汇总。测试专用采样记录与路由跟踪只在测试脚本内启用。
