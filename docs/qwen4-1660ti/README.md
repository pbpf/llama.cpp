# Qwen4-35B-A3B IQ4_XS 在 GTX 1660 Ti 上的实测与复现

2026-12-14 实际安装版本为 **qsa4fused**。这台 i7-9750H、64 GiB 内存、GTX 1660 Ti 6 GiB 的机器在正式服务验收中测得预填充 **308.11 token/s**，解码 **36.29 token/s**。五次独立复测的汇总分别是 304.09 和 35.69。两项同时超过 305 和 35 的有两轮。

## 选型

| 同场自然生成 | 轮数 | PP (token/s) | TG (token/s) | 平均请求耗时 | 双达标 |
|---|---:|---:|---:|---:|---:|
| guard | 3 | 293.90 | 35.51 | 61.13 s | 0/3 |
| qsa4fused | 5 | 304.09 | 35.69 | 59.23 s | 2/5 |
| qsa2fused | 2 | 310.75 | 34.73 | 58.22 s | 1/2 |

四查询版本保住了解码吞吐，五轮 PP 范围 300.62–308.61，TG 范围 34.9998–36.42。采样整卡峰值 5818 MiB，驱动报告可用 5929 MiB。其他程序占用显存时可能无法加载。

同一套 16384 token 合成提示、192 token 输出，单并发，禁用提示缓存复用和投机解码。每轮新进程预热后先做 440、69、69 token 的短请求。首个输出计入 PP，后续 191 步计入 TG。汇总用 token 总数除以累计耗时。131072 是预分配的上下文容量。

[每轮结果](trials.tsv) · [汇总](pp305.tsv) · [固定续写](fixed-sequence.tsv) · [CUDA 时间线](timeline.tsv) · [正式服务验收](production-speed.json) · [安装文件及模型 SHA-256](installed.sha256)

固定续写下四个输出摘要一致。自然生成时，四查询与 guard 只有一项输出摘要相同。相较四查询独立测试，正式安装后的四项输出全部一致。这些校验只覆盖所列样本。

## 源码路径

起点为上游 [7de1119](https://github.com/ggml-org/llama.cpp/commit/7de1119facdc7d8184594929e9182774beaf16c4)。早期的 [poll1 分支](https://github.com/pbpf/llama.cpp/tree/qwen4-1660ti-poll1) 与 [Q4_K_M 记录](Q4_K_M.md) 保留了原始配置。

1. [dc4a280](https://github.com/pbpf/llama.cpp/commit/dc4a280) 更新 IQ4_XS 的 AVX2 点积、专家淘汰和上传门槛。通过滑动窗口挑选连续专家，在上一投影计算期间预取。
2. [6bf9c6c](https://github.com/pbpf/llama.cpp/commit/6bf9c6c) 将 Qwen4 大批量预填充的 KV 行索引列表改成四查询一组。单 token 仍单独处理。TU116 的 IQ4_XS 和 Q4_0 MMQ 路径一次装入两半激活，每次迭代减少两次块内同步。

## 独立复现

需要 Linux、CUDA 13.0、兼容的 C/C++ 编译器、CMake、Ninja、OpenBLAS 和 OpenSSL。两片 IQ4_XS GGUF 放在同一目录，给脚本传入第一片。编译使用本机 CPU 指令集。使用独立的构建目录，并确保显卡有足够空闲显存。

```bash
git clone --single-branch -b qwen4-1660ti-iq4-xs https://github.com/pbpf/llama.cpp.git
cd llama.cpp
bash docs/qwen4-1660ti/configure.sh
cmake --build build-1660ti --target llama-server -j 4
bash docs/qwen4-1660ti/serve.sh build-1660ti/bin/llama-server \
    /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
```

脚本在 127.0.0.1 的 18081 端口启动独立进程，启用思考、1280 MiB 专家缓存、32 MiB 预取、Q8_0 KV、512 微批量、6 解码线程、8 批量线程和两个轮询值 1。正式路由器和网页界面由独立服务提供。实测包复用了已有对象并单独重编修改单元，全新构建的文件哈希可能不同。

另开终端进入仓库目录，测试窗口覆盖和一次长提示。单独发送长提示时，专家热度与完整四请求序列不同。

```bash
c++ -std=c++17 -O2 docs/qwen4-1660ti/test-window.cpp -o build-1660ti/test-window
build-1660ti/test-window
python3 docs/qwen4-1660ti/long_prompt.py
```

[历史脚本、逐轮记录及部署参数](https://github.com/pbpf/llama.cpp/tree/archive/qwen4-1660ti-records) · [17 份时间线](https://github.com/pbpf/llama.cpp/tree/archive/qwen4-1660ti-nsight) · [实验源码快照](https://github.com/pbpf/llama.cpp/tree/archive/qwen4-1660ti-experiments)
