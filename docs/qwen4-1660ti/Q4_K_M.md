# 旧版 Q4_K_M · 在 GTX 1660 Ti 上运行 Qwen4-35B-A3B

本分支以 `ggml-org/llama.cpp` 的 [7de1119](https://github.com/ggml-org/llama.cpp/commit/7de1119facdc7d8184594929e9182774beaf16c4) 为起点。测试平台为 GTX 1660 Ti 6 GiB、i7-9750H、64 GiB 内存、Linux、CUDA 13.0，模型为两片 UD-Q4_K_M GGUF。只验证了单 GPU、单并发、关闭 MTP 的文本推理。保留上游许可证。

## 改动记录

| 提交 | 改动和作用范围 |
|---|---|
| [7264da9](https://github.com/pbpf/llama.cpp/commit/7264da9) | 给 sm_75 增加可选的 DP4A 量化矩阵乘和 Q8_0 矩阵向量乘路径。按架构选择，其他 sm_75 GPU 也可能受影响。 |
| [2c4dd0e](https://github.com/pbpf/llama.cpp/commit/2c4dd0e) | 减少单 token 专家计算中的重复读写和空工作，压紧 CPU 专家编号，重叠共享专家分支与主机计算。 |
| [55c1c58](https://github.com/pbpf/llama.cpp/commit/55c1c58) | 用 AVX2 重排 Q4_K 和 Q5_K 的缩放参数。 |
| [ac69cb2](https://github.com/pbpf/llama.cpp/commit/ac69cb2) | 对 256 选 8 的解码路由按近期热度和顺序选择上传的专家，每层每步最多上传一个缺失专家，其他缺失交给 CPU。 |
| [4daabe3](https://github.com/pbpf/llama.cpp/commit/4daabe3) | 提前分配共享的索引掩码，减少临时缓冲碎片。通过 `GGML_COMPACT_INDEXER=1` 启用。 |
| [bf62c20](https://github.com/pbpf/llama.cpp/commit/bf62c20) | 单 CUDA 设备、已注册主机权重、大批量且满足布局条件时，用第二条流预取下一投影的部分专家权重。用 `LLAMA_MOE_PREFETCH_MIB=32` 指定暂存容量。 |

## 构建与运行

在本仓库根目录运行。需要 CMake、Ninja、兼容 CUDA 的 C/C++ 编译器、OpenBLAS、OpenSSL 和 CUDA Toolkit。脚本默认使用 `/usr/local/cuda-13.0`，可通过 `CUDA_ROOT` 指定工具链。请选空的构建目录。编译会启用本机 CPU 指令集，生成的程序不保证适用于其他 CPU。

```bash
bash docs/qwen4-1660ti/configure.sh
cmake --build build-1660ti --target llama-server -j 4
bash docs/qwen4-1660ti/serve-q4km.sh build-1660ti/bin/llama-server \
    /path/to/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
```

第二片放在第一片旁边。启动脚本仅监听本机，默认端口为 18081，可用 `PORT` 调整。该脚本集中列出了实测的环境变量和参数，包括 `--poll 1 --poll-batch 1`。实测包沿用上游工具和既有对象，CPU 后端单独关闭了 OpenMP。这里为了复现 ggml 自有线程池，在一次独立配置里全局关闭 OpenMP。两种构建不保证字节相同。

另开终端执行下列测试。第一条仅在 CPU 上模拟预取边界。第二条发送一次 16384 token 合成提示，关闭提示缓存复用并生成 192 个 token。

```bash
python3 docs/qwen4-1660ti/test-prefix.py
python3 docs/qwen4-1660ti/long_prompt.py
```

## 如何读数据

[逐轮记录](measurements.tsv) 中每个正式对比轮次都重新启动进程，先用 16 个输出 token 预热，再依次完成 440、69、69、16384 个输入 token 的四个请求，每次输出 192 个 token。表中仅列最后一个请求。脚本仅复现最后一条合成请求，未复现前面请求积累的专家热度。长提示温度为 0，种子为 42。PP 为 16384 除以预填充秒数，TG 为余下 191 个解码步除以解码秒数。汇总用总 token 数除以总用时。

| 新第一片，896 MiB 缓存 | 轮数 | PP（token/s） | TG（token/s） | 两项过线 |
|---|---:|---:|---:|---:|
| 只改分配顺序 | 3 | 257.21 | 30.14 | 1/3 |
| 增加 32 MiB 预取，默认轮询 | 3 | 266.23 | 29.74 | 2/3 |
| 预取，轮询 1 | 3 | 264.15 | 30.17 | 2/3 |
| 预取，轮询 0 | 1 | 265.48 | 26.07 | 0/1 |
| 安装后经路由器，轮询 1 | 1 | 264.06 | 29.59 | 0/1 |

目标为 PP > 260 和 TG > 30。轮询 1 的独立测试最低 TG 是 29.62。各组串行，温度和后台负载会变动。旧第一片仅在默认轮询等探索设置下比较，第二片相同，不能据此给 MTP 权重本身归因。第一组第三轮测量完整，外层脚本在测量结束后有一次命令错误。额外的解码页锁定、OpenMP 等待参数试验未放入此表。

CUDA 计算缓冲从 514.64 降至 393.18 MiB，预取另占 32 MiB。测试卡可用总量为 5929 MiB，独立版采样峰值 5843 MiB，正式路由 5850 MiB。留给其他应用的显存很少。128K 是预分配的上下文容量，速度测试只覆盖 16K 输入。四项输出哈希对照的是同一模型和缓存设置下的自适应路由基线，不能作为通用质量结论。

使用已安装程序在独立端口试跑本页的两个启动和请求脚本，单独发长提示测得 PP 263.58、TG 28.65 token/s。此项直接从空闲状态开始，没有先跑三条短提示，因此单列，未并入上表。
