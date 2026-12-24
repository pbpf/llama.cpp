# Qwen4-35B-A3B 在 GTX 1660 Ti 上的 v1.2.0 融合版

使用两片 UD-IQ4_XS、i7-9750H、64 GiB 内存和 6 GiB GTX 1660 Ti。保持 131072 上下文、512 微批量与 1280 MiB 专家缓存。实测输入为 16384 token，每次生成 192 token。

| 独立五轮 | PP（tk/s） | TG（tk/s） | 整卡采样峰值 |
|---|---:|---:|---:|
| 升级前的 qsa4fused | 314.67 | 36.25 | 5787 MiB |
| 上游 v1.2.0 | 183.05 | 34.03 | 5841 MiB |
| 融合版 | **339.27** | **37.13** | **5781 MiB** |

PP 五次均超过 330。TG 最快为 38.45，未达到 39。另做三组视觉开关配对实验，启用 CPU 视觉编码后，纯文本 PP 下降 0.27%，TG 下降 0.96%。正式图文入口重载并按相同顺序预热后，单次测得 341.15 和 37.51，四个样本的输出摘要与独立运行一致。

[完整测试报告](RESULTS.md) · [测量方法](METHOD.md) · [修改清单](commits.json) · [Git 补丁](v120-1660ti.patch) · [归档校验和](SHA256SUMS)

## 源码与演进

基线为 [ggml-org/llama.cpp v1.2.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.2.0) 的 7b923e6。此前的 [IQ4_XS 分支及历史试验](https://github.com/pbpf/llama.cpp/tree/dd55714438f96e7d4661c6a8600e19ace72c0668/docs/qwen4-1660ti) 独立保留。四次源码提交合计修改 14 个文件，增加 879 行、删除 61 行。实测程序对应最后一条源码提交。

| 提交 | 改动 |
|---|---|
| [be9d29f](https://github.com/pbpf/llama.cpp/commit/be9d29f51a2d26660b7b4240694f3f3972f21933) | 移植 CPU 量化点积、单 token 专家合并、TU116 CUDA 内核、稀疏注意力索引和专家缓存策略 |
| [6b8ccf2](https://github.com/pbpf/llama.cpp/commit/6b8ccf2c5278da67cf9b997dcc803ec31d442ed2) | 解耦计算缓冲借用上限和 CPU/GPU 分配阈值 |
| [3d88c1c](https://github.com/pbpf/llama.cpp/commit/3d88c1cd2cafd7bac7e30418c3aec2f329419194) | 限制 TU116 矩阵向量分支的输出精度，加入专家分块顺序对照 |
| [ad8d5f4](https://github.com/pbpf/llama.cpp/commit/ad8d5f4fa492efc20834885e952f09923990a637) | 合并连续的未驻留专家预取区间，控制借用层数和查询分组 |

## 复核与重建

在仓库根目录运行下列命令可离线校验。需要 Git 和 Python 3，完整历史或包含上述四次提交及其基线的浅克隆即可。校验不访问推理服务。

```bash
cd docs/qwen4-1660ti
sha256sum -c SHA256SUMS --quiet
python3 -B bench/audit-archive.py
python3 -B bench/tables.py
```

从仓库根目录在新目录构建本次实测源码。构建脚本针对 Linux、x86-64、CUDA 13.0 和 SM 75，需要 GCC、CMake、Ninja、OpenBLAS 等依赖。Git worktree 共用对象数据库，构建输出各自独立。

```bash
lab=$(mktemp -d)
git worktree add --detach "$lab/stock" 7b923e60af99239b876f33c192b736623ab573cf
git worktree add --detach "$lab/fusion" ad8d5f4fa492efc20834885e952f09923990a637
cp docs/qwen4-1660ti/build.sh "$lab/"
mkdir "$lab/logs"
cd "$lab"
bash build.sh stock
bash build.sh fusion
```

[服务参数](98-v120-fusion.conf) 记录相对旧部署新增的五项环境变量。复现完整环境还需要查看 [图文启动参数](bench/serve-vision.sh)、[候选参数](candidate.txt) 和 [模型预设](Qwen4-35B-A3B-think.ini.example)。模型入口为 `Qwen4-35B-A3B-think`，旧名称保留为兼容别名。视觉模块使用 CPU，正式图像上限为 1024 token。图文切换测速沿用默认图像上限并只发送文本。Pi 的默认模型与预热脚本、WorkBuddy 本地模型均已改用新名称。客户端的私人配置未包含在仓库内。

## 记录范围

- [42 次自然生成](trials.tsv) 包括前期检查、参数筛选、[15 次三版确认](comparison.tsv) 和 [6 次视觉开关对照](vision-comparison.tsv)。[固定续写](fixed.tsv) 另计三次。单次调参数据不混入主表。
- [日志目录](logs) 保留每轮参数、输入与输出摘要、计时、显存采样、缓存统计、固定续写逐步匹配和时间间隔。服务日志摘录限于诊断行。原始生成正文、采样 token 序列、私有会话、凭据、模型权重与构建二进制均不发布。主机目录已匿名化。
- [图文验收](installed.json)、[正式入口重载前](production-speed.json) 和 [重载后](production-fresh.json) 分别保存。第一次网页探测未声明支持 gzip，修正后通过。视觉对照校验最初把不同临时端口也算作参数差异，修正端口比较后六次数据全部通过。历史日志保留了这两次校验失败的记录。
- [升级前](manifests/original.json) 与 [升级后](manifests/installed.json) 为文件摘要。配置、服务快照和旧程序的备份保留在原主机。
- 本目录里的代码包括早期对照、一次性移植脚本和原机部署脚本。源码分支已经含全部补丁。只需查看结果时使用上面的离线校验命令。运行推理测试、部署或验收脚本会访问本机 8081、卸载模型或替换安装文件，且依赖原机目录、服务状态和备份。请先检查具体脚本和环境。
