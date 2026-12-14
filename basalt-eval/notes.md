# Basalt 在本机 Qwen4 上的验证记录

## 结论

本机继续使用已安装的 llama.cpp tg-k-scales。Basalt 官方主卡路径无法在 GTX 1660 Ti 上运行。[同一 Qwen4 dense_tc 模块的 PTX 对照](ptx-diff.txt)显示，编译成 SM 7.5 的 48 个入口中，47 个只触发 trap，另一个直接返回，SM 12.0 对照组没有这两类空实现。这一统计只覆盖该模块。

复测 CPU 专家耗时如下。单位为每步毫秒，最后一列为 Basalt 相对 llama.cpp 的速度变化。

| 路由来源 | llama.cpp | Basalt | 速度变化 |
|---|---:|---:|---:|
| copy 440 | 11.934 | 11.961 | −0.23% |
| original 69 | 10.782 | 10.591 | +1.80% |
| sampling 69 | 11.279 | 11.394 | −1.01% |
| long 16384 | 13.105 | 13.238 | −1.00% |
| 四组等权 | 11.775 | 11.800 | −0.21% |

首轮综合 +1.50%，无缺页复测 −0.21%，两轮方向不一致。复测每一对相邻轮次综合变化依次为 +0.59%、+0.06%、+1.44%、−4.26%。[抽查](replay.log)的 1,466,368 个浮点值相对 L2 误差为 1.18 × 10⁻⁷。

长提示每步逻辑读取 355.05 MB 专家权重，两端的等效吞吐约 27.1 和 26.8 GB/s。[本机历史连续内存读取](../llama-cuda-perf/results/tg-bandwidth.txt)为 33.61 GB/s，这些数字提示内存带宽值得关注，无法代替物理 DRAM 计数器。以历史长提示 32.74 ms/步计算，若希望 TG 提升 10%，需净省约 2.98 ms/步，相当于当前独立 CPU 专家耗时的约 23%。本次重放没有显示这种收益。

## 环境与边界

- 上游 [Basalt eb3c840](https://github.com/jesdga95/basalt/tree/eb3c840dbe653b767ecb77dd59f709c0df7f9550)，本机 i7-9750H、GTX 1660 Ti 6 GiB、CUDA 13.0.88，GPU 功率限制由驱动报告为 N/A。测试不运行 GPU 推理，不改服务或模型。
- [官方支持平台](https://github.com/jesdga95/basalt/blob/main/docs/platforms.md)要求 x86-64 主卡为 Blackwell SM 12.0。[Qwen4 模型文档](https://github.com/jesdga95/basalt/blob/main/docs/models/qwen4-35b-a3b.md)中的 NVFP4 包与 DFlash 2 设置和本机 UD-Q4_K_M、关闭推测解码的配置不同。
- [本机配置失败日志](configure-sm75.log)和[硬件检查](machine.json)均定位到 SM 7.5。硬件检查直接调用原版 doctor 的 machine_report，独立链接了机器检查部分。使用官方架构配置单独编译 CPU 库，未运行完整服务端。
- 两个 GGUF 分片由官方转换器识别为 qwen4exp。默认预检发现多项 Q8_0 投影需要 BF16，[兼容模式预检](convert-compat.log)估算生成 33.332 GiB，排除第 41 个草稿层。预检不写实际模型，也无法证明模型能完成加载。

## CPU 专家重放

- [prepare.py](prepare.py) 读取原有四份 .routes，以 llama.cpp 的缓存模拟器按 896 MiB 和 CPU share 0.9 重建 CPU 专家编号。每组使用最后 191 个单步解码位置，每步 40 层，每层 8 个路由槽。两端使用相同的 CPU 专家集合，未比较 Basalt 自身缓存置换策略。
- 从原 GGUF 读取 IQ4_XS、Q4_K、Q5_K、Q6_K 的真实专家权重。llama.cpp 直接使用原布局，Basalt 使用临时内存文件将同一专家 gate、up、down 字节依次拼接，计算结束自动释放。激活用同一随机种子固定，未记录原始隐藏状态。
- [replay.cpp](replay.cpp) 通过正式版 tg-k-scales 的 libggml-cpu 和 libggml-base 执行两个 mul_mat_id、SwiGLU 和 down 的单步图。另一端用原版 Basalt 的 native_quant_act 和 ExpertPool::run_split_multi_native。总计算线程均为 8，Basalt 为 7 个工作线程与调用线程。各自使用独立进程和本身的线程调度方式。
- 只计 CPU 专家投影与激活、线程调度。两端都不含路由选择、最终加权求和、共享专家、GPU 算子、PCIe 传输、KV 缓存和采样。每组首步对全部活动专家输出作数值抽查。该项无法验证生成质量或端到端 PP/TG。
- 第一轮 [ABBABAAB](first-pass/replay.tsv) 的 llama.cpp 映射存在少量次缺页，已保留原记录。复测前预触及每个权重切片的末页，采用 [BAABABBA](replay.tsv) 且轮换用例顺序，使两端在四个位置各出现一次。A 为 llama.cpp，B 为 Basalt。各进程预热 12 步。各用例取四次中位数，综合值先取每轮四个用例的均值，再对每端四轮取中位数。速度差用 A 耗时除以 B 耗时再减一。
- [汇总](summary.txt) 中 TG_model 只是敏感度算例。将重放所省时间全部从[历史生产单步耗时](../llama-cuda-perf/deploy-tg-direct-dma/verify-production.json)中扣除，以估计对应幅度。实际存在 CPU 与 GPU 并行以及内存竞争，无法由该算例推断 Basalt 整机吞吐。

## 复现

在本目录下运行下面的命令。build-replay.sh 对照端使用正式版私有库路径，两个可执行文件独立链接。需要原始模型、路由和约 15 GiB 临时内存，另建议为 GGUF 文件缓存预留至少 16 GiB。

```bash
export https_proxy=http://127.0.0.1:3128
export CUDAToolkit_ROOT=/usr/local/cuda-13.0
export CUDACXX=/usr/local/cuda-13.0/bin/nvcc
export PATH=/usr/local/cuda-13.0/bin:/usr/bin:/bin
unset LD_LIBRARY_PATH LIBRARY_PATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH CPATH CMAKE_PREFIX_PATH
cmake -S upstream -B cpu-diag -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS=qwen4exp -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=ON -DBASALT_BUILD_BENCH=ON
ninja -C cpu-diag -j 6 kernels_cpu kq_cpu_rows_test doctor_test
ctest --test-dir cpu-diag -R '^(doctor_test|kq_cpu_rows_test)$' --output-on-failure
bash build-replay.sh
python3 -B prepare.py
OPENBLAS_NUM_THREADS=1 python3 -Bu run.py 191 BAABABBA 8 > repeat.tsv 2> repeat.log
python3 -B summarize.py repeat.tsv
```

单独运行下列检查。第一项将设备诊断写入 machine.json，在此机器因 GPU 架构返回失败。第二项输出针对 SM 7.5 编译的 Qwen4 dense_tc 设备代码摘要。第三项只检查转换规划。

```bash
bash doctor-build.sh
bash gen-ptx.sh
python3 -B upstream/tools/convert/convert.py --gguf /opt/llama/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --no-vision --dry-run --compat-bf16 --out Qwen4.basalt
```
