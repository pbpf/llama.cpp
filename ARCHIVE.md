# 2026-12-14 归档与清理回执

5 个分支均已从 GitHub 重新拉取。远端提交、完整 Git 树、文件模式和对象校验通过。保留先前的默认分支及原始发布历史。

| 分支 | 首次回读提交 | 文件数 |
|---|---|---:|
| [正式 IQ4_XS 源码](https://github.com/pbpf/llama.cpp/tree/qwen4-1660ti-iq4-xs/docs/qwen4-1660ti) | [dd55714](https://github.com/pbpf/llama.cpp/commit/dd55714438f96e7d4661c6a8600e19ace72c0668) | 5127 |
| [实验源码快照](https://github.com/pbpf/llama.cpp/tree/archive/qwen4-1660ti-experiments) | [72b0f3a](https://github.com/pbpf/llama.cpp/commit/72b0f3af282bebca24bbf5bd310e73b4c2f3dae3) | 5111 |
| [旧版 v1.0.0 分词器](https://github.com/pbpf/llama.cpp/tree/archive/qwen4-v1.0.0) | [bcbc902](https://github.com/pbpf/llama.cpp/commit/bcbc90252072bfdde73c8adc30c9f24fa054d649) | 4163 |
| [实验与部署记录](https://github.com/pbpf/llama.cpp/tree/archive/qwen4-1660ti-records) | [a12e185](https://github.com/pbpf/llama.cpp/commit/a12e1853d6fea85b3755079e47424943fbbced58) | 4176 |
| [Nsight 时间线](https://github.com/pbpf/llama.cpp/tree/archive/qwen4-1660ti-nsight) | [3058a1b](https://github.com/pbpf/llama.cpp/commit/3058a1b796624f71cd7658052aa19dc7a46a3877) | 21 |

实验和时间线另外下载了 GitHub 生成的源文件包，逐项核对内容和执行位。实验包的 4165 个普通文件通过 SHA-256 校验。使用公开副本复算的 32 轮明细与汇总均匹配，四查询融合版五轮 PP 304.091、TG 35.6901 token/s。17 份时间线均已在归档前还原并核对事件列。

## 本地保留范围

本次清理包含 llama.cpp 的本机 CUDA 调优、v1.0.0、v1.1.1、上游副本和 Basalt 对照工程。清除工作树、实验补丁、开发脚本、独立构建及临时分析工具。相关目录的磁盘占用由 13,944,709,120 字节降到 3,386,667,008 字节，减少约 9.83 GiB。统计不含归档临时目录。

保留已安装的运行文件、模型权重、服务配置、回滚包及其依赖、原始测量记录和文章。机器特有的 Nsight 原件、浏览器临时信息和原始 token 序列留在本机。其他独立工程及共用系统缓存未清理。

清理后重新校验了已安装程序、动态库、配置和旧版备份。8081 路由进程未重启，IQ4_XS 已加载，网页在支持 gzip 的客户端返回 HTTP 200。

## 如何在原机重新取得回滚工具

仅适用于这台机器的 qsa4fused 安装及相应的 guard 备份。确认已加载该模型。在 Bash 中下载记录分支并校验，当前目录需允许创建新目录。

```bash
git clone --single-branch --branch archive/qwen4-1660ti-records https://github.com/pbpf/llama.cpp.git qwen4-records
cd qwen4-records
sha256sum --quiet -c SHA256SUMS
```

以下步骤在临时目录重建安装校验所需的文件。保留原机的权重元数据，检查两份清单和在线服务。清理完成后，这段只读校验已实际运行通过。

```bash
set -eu
archive_root="$PWD"
lab="$HOME/Download/llama-cuda-perf"
work=$(mktemp -d)
mkdir -p "$work"/{deploy-iq4-final/candidate/lib,deploy-iq4-policy,iq4-pp305,tg-vram-study}
cp "$archive_root"/llama-cuda-perf/deploy-iq4-final/release.py "$work/deploy-iq4-final/"
cp "$archive_root"/llama-cuda-perf/deploy-iq4-policy/{benchmark,check_router,service}.py "$work/deploy-iq4-policy/"
cp "$archive_root/llama-cuda-perf/deploy-iq4-policy/smoke.json" "$work/deploy-iq4-policy/"
cp "$archive_root"/llama-cuda-perf/iq4-pp305/benchmark.py "$work/iq4-pp305/"
cd "$work/deploy-iq4-final"
cp "$lab"/deploy-iq4-final/{backup.sha256,candidate.sha256,release.json,reference-runtime.json,presets.*.json} .
ln -s "$lab/deploy-iq4-final/previous" previous
cp /opt/llama/lib/{libllama.so.1.1.1,libggml-cuda.so.1.2.0} candidate/lib/
cp /opt/llama/model.ini candidate/
sha256sum --quiet -c backup.sha256
sha256sum --quiet -c candidate.sha256
python3 -B release.py verify
```

只有需要切回 guard 时，才在上述最后所在的临时目录执行 `python3 -B release.py rollback`。这个操作会等待空闲、停止服务、更换库并重新拉起模型。本次归档没有执行切换。如原机环境、模型、库或配置已经变更，请先核对差异。
