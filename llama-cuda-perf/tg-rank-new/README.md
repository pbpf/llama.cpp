# Qwen4 更新后第一分片的独立对照

[实机结论与统计](report.md) · [双 token 完整补丁](adaptive.patch) · [单 token 补丁](../tg-rank-study/adaptive.patch) · [仅双 token 差异](pair-only.patch)

## 模型与隔离

私有目录 [model](model/) 将新的第一分片与不变的第二分片配对。两个入口都是软链接。每轮重新读取私有进程 /proc 映射确认实际加载路径，详见 [MTP 示例](screen-C1.runtime.json) 和 [普通解码示例](core-A3.runtime.json)。

- 第一分片为 /home/benchmark/Download/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
- 第二分片为 /opt/llama/models/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf
- [头部及张量布局](model-headers.txt) 表明第二分片只包含 per_layer_token_embd.weight。第一分片共 911 个张量，头部相同。cmp 对比从文件开头到首个不同字节 22180463713，后续按张量比较。新的第一分片与原文件的差异限于 blk.40 内的 30 个 MTP 张量。[差异清单](changed-tensors.txt) 最后两列为新旧张量区域的 SHA-256。可用 `python3 -B diff-weights.py` 重做全量比较。实验未调用原有外置 Q8_0 草稿权重。
- 实验仅启动临时回环地址服务。正式路由 8081 仅做空闲或健康检查。监测发现正式服务要加载模型时会停止私有测试。构建、服务、预设、外置草稿文件和原模型均未被替换。

## 版本与算法

基线 A 是 [tg-k-scales](../tg-k-scales/)，与正式运行的服务器和库逐个对比。独立构建 B 是 [tg-adaptive-rank](../tg-adaptive-rank/)，C 是 [tg-adaptive-pair](../tg-adaptive-pair/)。两者仅替换各自目录内的 libllama。使用 7de1119 上原部署补丁复原的源码、已有编译选项和无关目标文件，独立写入生成文件和产物。未修改原始 source 工作区，未引用 /opt/llama/lib 或 MATLAB 的 CUDA。详见 [构建核验](package-audit.txt) 和 [复原对照](../tg-adaptive-study/build-control.log)。

- B 和 C 默认保留现有策略，只有在启动该进程前设定 `LLAMA_MOE_CACHE_ADAPTIVE=1` 才开启。适用条件包括 CPU 分担开启、每层 256 选 8、使用主机管理缓存、未设置额外 CRF 准入门槛。专家热度半衰期从 128 缩短为 16 个 token。预填充沿用原分配比例和余数累积规则，热度历史会改变。未修改专家路由集合、量化权重、采样器或 CUDA 算子。
- B 根据层内缺失数量、衰减热度和当前 8 个专家的路由位置，在单步解码时最多上传 1 个专家。低缺失时由 CPU 接手，缺失较多时适当放宽上传条件。[单步方法](../tg-rank-study/README.md) 记录了门槛、位置权重和筛选依据。
- C 包含 B 的策略，还对两 token 的目标验证做分配。先将两行同一个专家的路由位置系数相加，再乘以专家热度打分。缺失的不同专家少于 3 个时全交给 CPU。否则按 16 个路由位置中的未命中次数 w 决策。w 达到 6，或首位得分达到待淘汰热度的 2.4 × (6 − w) 倍时，上传一个专家。w 至少为 11、不同缺失专家至少为 8，且第二位得分不低于待淘汰热度时，再上传一个。余下的缺失专家交给 CPU。路由与槽位映射的小块数据复用已有页锁定缓冲区。策略的输入是每层当前的路由和缓存状态，不采集在线时延或温度反馈。
- [8 万次 ASan 与 UBSan 检查](checks.txt) 覆盖单 token、双 token、四 token、重复 ID、槽位冲突和已命中槽位保留。所用 [检查代码](verify-pair.cpp) 通过源文件提取实际缓存管理代码。

## 实验口径

- core 使用当前正式预设的模型参数。上下文容量 131072，896 MiB 专家缓存，0.9 CPU 分担参数，8 线程、8 专家线程，Q8_0 主模型 KV，批量 2048，微批量 512，无推测解码。A 与 B 按 ABBA 交替。
- screen 和 twin 均启用第一分片的内置 MTP，每次最多草拟 1 个 token。原批量下的显存分配失败，见 [默认草稿](mtp-probe.server.log) 与 [Q8_0 草稿](mtp-q8.server.log)。保留主模型上下文容量、专家缓存预算、线程和 KV 精度，双方统一用批量 512、微批量 64、草稿 KV Q4_0、草稿微批量 8。screen 是前三个提示的双向复测，twin 是包含长提示的追加测试。这些结果仅在同组内比较改动。MTP 占用部分专家缓存预算，实际槽位为 83、269、83，MTP 层为 0，普通解码为 86、277、86。日志显示 MTP 主模型实际分配 866.84 MiB，命令行预算始终为 896 MiB。
- 每个进程先热身 16 个 token，按固定顺序处理提示，禁用提示词复用。前三个样例分别输入 440、69、69 个 token，长提示输入 16384 个 token。各输出 192 个 token。复制和原始问题温度为 0，种子为 42 和 7。采样温度 0.7，top-p 0.95，top-k 20，种子 7。长提示温度 0，种子 42。提示和测量脚本在本目录。[运行脚本](run.sh) 启动的正式对照均记录路由，不使用固定输入或测试采样包装。
- 休眠前的试跑与恢复后的完整对照分开。[系统休眠](suspend.txt) 打断了 core-B1，未完成的生成请求没有计入速度。重新运行时使用新标签。screen-A1 和 screen-B1 用于诊断仅针对单 token 的策略，两者没有纳入 C 的对照。
- [逐步路由重放](route-eval.py) 区分预填充、检查点和实际解码，按每次输出 191 步减去接受的草稿数确定解码调用数。每次目标调用逐层统计不同的专家。双 token 共同使用的专家在同一层只计一次。小批量汇总包含热身与短预填充，MTP 组与服务最终计数核对，报告的 TG 命中率仅含对应样例的解码部分。普通解码的默认日志不打印汇总，其命中率来自逐层重放。CPU 与 PCIe 字节量按各层 GGUF 专家大小估算，不等于实测物理带宽。
- [审计与统计](group-audit.py) 校验各轮实际命令、环境、权重、动态库、提示和输出长度。TG 按总解码步数除以总解码秒数，首个输出计入预填充。PP 按总输入 token 数除以总预填充秒数。保留全部慢步。两次同版本输出哈希由 TSV 提供。不同硬件计算路径可能改变输出，不据此判断质量。

## 本机复现

需要当前本地工作区的历史构建及两个模型分片。先在 [单步实验目录](../tg-rank-study/) 执行 `bash prepare.sh` 可重建 B。已有构建可直接复测。仅在对应目录的二进制空闲时重新构建。

```bash
env -i HOME=/home/benchmark LANG=C.UTF-8 PATH=/usr/local/cuda-13.0/bin:/usr/bin:/bin bash prepare.sh
bash run.sh screen-A5 screen-C5 screen-C6 screen-A6
python3 -B route-eval.py screen-A5 screen-C5 screen-C6 screen-A6
bash run.sh core-A5 core-B5 core-B6 core-A6
python3 -B route-eval.py core-A5 core-B5 core-B6 core-A6
```

测量标签可换为未使用的名字，保留首字母对应的版本。原始对照按 [group-audit.py](group-audit.py) 文件头部的标签列表汇总。运行 `python3 -B group-audit.py` 和 `python3 -B make-report.py` 可重新生成已保存轮次的统计。
