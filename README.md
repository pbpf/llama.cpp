# Qwen4-35B-A3B 在 GTX 1660 Ti 上的实验记录

[归档校验、清理回执及原机回滚工具的恢复步骤](ARCHIVE.md)
最后安装于 2026-12-14。可直接编译的 [IQ4_XS 源码和运行说明](https://github.com/pbpf/llama.cpp/tree/dd55714438f96e7d4661c6a8600e19ace72c0668/docs/qwen4-1660ti) 位于单独的发布分支。本分支保留从 Q4_K_M 到 IQ4_XS 的实验脚本、历史选项、候选补丁、逐轮数据和部署记录。

## 从哪里开始

| 内容 | 记录 |
|---|---|
| 最终验收 | [选型说明](llama-cuda-perf/deploy-iq4-final/README.md) · [生产测速](llama-cuda-perf/deploy-iq4-final/production-speed.json) · [配置及哈希](installed/) |
| PP 和 TG | [完整 32 轮](llama-cuda-perf/iq4-pp305/trials.tsv) · [统计](llama-cuda-perf/iq4-pp305/pp305.tsv) · [固定续写](llama-cuda-perf/iq4-pp305/fixed-sequence.tsv) |
| CUDA | [17 份可还原的时间线](https://github.com/pbpf/llama.cpp/tree/3058a1b796624f71cd7658052aa19dc7a46a3877) · [热点](llama-cuda-perf/iq4-pp305/timeline.tsv) · [融合及 PTX](llama-cuda-perf/iq4-pp305/) |
| 专家工作分配 | [缓存选型](llama-cuda-perf/iq4-xs-cache/README.md) · [淘汰、预取和 AVX2](llama-cuda-perf/iq4-policy/comparison.tsv) · [guard 部署](llama-cuda-perf/deploy-iq4-policy/README.md) |
| IQ4_XS | [量化对照](llama-cuda-perf/iq4-xs-ab/README.md) · [质量测试](llama-cuda-perf/iq4-xs-quality/conclusions.md) · [复测](llama-cuda-perf/iq4-xs-quality/repeat.md) · [换权重](llama-cuda-perf/deploy-iq4-xs/README.md) |
| Q4_K_M | [早期对照](llama-upstream-20261210/local-results/benchmarks.jsonl) · [旧版质量评估](llama-cuda-perf/quality/scorecard.json) · [采样与路由](llama-cuda-perf/results/) · [自适应策略](llama-cuda-perf/tg-adaptive-study/README.md) · [新分片](llama-cuda-perf/tg-rank-new/README.md) · [显存和轮询](llama-cuda-perf/tg-vram-study/README.md) |
| 其他对照 | [Basalt CPU 重放与 GPU 兼容性](basalt-eval/notes.md) · [构建参数](history/build-options.tsv) · [部署历史](deployment-history/) · [调优文章及演示](article/) |

正式服务的 16K 单次验收是 PP 308.11、TG 36.29 token/s。五轮独立复测汇总 PP 304.09、TG 35.69，2/5 同时超过 305 和 35。上下文容量 131072，每次测试 16384 个输入 token，192 个输出 token。TG 基于后续 191 个解码步计算。

## 复算

在本分支的副本中用 Python 3 重建两张表。分析仅使用已有测量数据。

```bash
sha256sum -c SHA256SUMS --quiet
python3 -B llama-cuda-perf/iq4-pp305/analyze.py
python3 -B llama-cuda-perf/iq4-pp305/report.py
```

原始中途统计保存在 [early](llama-cuda-perf/iq4-pp305/early/)。历史脚本依赖当时的工作目录和库，部署及清理脚本会修改系统。请先阅读再决定是否使用。原始回退程序要求本机备份和清单齐全。

## 源码对应关系

- [v1.0.0 分词器](https://github.com/pbpf/llama.cpp/tree/archive/qwen4-v1.0.0) 修改了 b1b770d 上的 qwen4 识别。另有独立的 [llama-110](https://github.com/pbpf/llama.cpp/tree/archive/llama-110) 和 [llama-111](https://github.com/pbpf/llama.cpp/tree/archive/llama-111) 工作树归档。
- [v1.1.1](https://github.com/ggml-org/llama.cpp/tree/1579b02545274244eb159d204218d8dfab37baf0) 旧源码与下载包逐文件相同。[本机配置脚本、测试和原包哈希](llama-v1.1.1-opt/) 单独存放。
- [实验代码快照](https://github.com/pbpf/llama.cpp/tree/72b0f3af282bebca24bbf5bd310e73b4c2f3dae3) 保留以 7de1119 为起点的 15 个本地文件改动。[发布补丁](llama-cuda-perf/deploy-iq4-final/release.patch) 的基线是 [poll1](https://github.com/pbpf/llama.cpp/tree/0eb81ea9042cf0c3f62b26565283dd688bca5851)，已包含 guard。
- Basalt 的上游版本是 [eb3c840](https://github.com/jesdga95/basalt/tree/eb3c840dbe653b767ecb77dd59f709c0df7f9550)，本地仅在独立目录编写对照程序。

## 文件清单

[inventory.tsv](inventory.tsv) 记录源文件的尺寸和 SHA-256。[SHA256SUMS](SHA256SUMS) 对应本分支公开的实际内容。主机名和本地账户路径使用占位值，代码中的 `/home/benchmark` 与 `__LOCAL_USER__` 分别对应原用户主目录和登录名。

性能响应中的原始文本和模型推理字段以长度和 SHA-256 代替。质量测试保留题目、最终回答及评分。逐 token 的时间戳与路由记录可用于分析延迟。原始 token 序列仅登记摘要。时间线只导出分析所需的事件和名称。权重、安装二进制、构建目录、工具安装包、浏览器会话和登录信息均未上传。
