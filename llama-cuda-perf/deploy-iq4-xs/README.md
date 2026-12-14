# Qwen4-35B-A3B IQ4_XS 安装记录

2026-12-14，正式预设 `Qwen4-35B-A3B-text-think` 已切换到 IQ4_XS，访问 [本机页面](http://127.0.0.1:8081/)。启动时从 /opt/llama 读取权重，不依赖 Download 或 Data 盘。

## 当前安装

- [两片 IQ4_XS 实体文件](/opt/llama/lib/llama.cpp/models/) 共 32,036,540,704 字节。原 models 目录由 root 管理，使用同一 NVMe 上可写的 llama.cpp 子目录。更新整个 /opt/llama/lib 时请保留该目录。两片文件均非软链接或硬链接，读回的 [SHA-256](IQ4_XS.sha256) 与下载原件一致。
- [model.ini](/opt/llama/model.ini) 仅改变该预设的模型位置和 `reasoning = on`。其他三个预设实际参数不变。上下文 131072，批量 2048，微批量 512，专家缓存 896 MiB，预取 32 MiB，Q8_0 KV，单并发，8 线程，poll 和 poll-batch 均为 1，关闭投机解码。
- [systemd 配置](/home/benchmark/.config/systemd/user/llama-vision.service.d/90-qwen4-iq4-xs.conf) 更新服务说明，并清除用户会话可能传入的全局模型路径、思考开关和思考预算覆盖项。原有四个调优配置及二进制文件均保留。
- [验证记录](verify-new.json) 确认进程映射到两片新权重，CUDA 13.0 运行库和调优环境与切换前相同，未加载 MATLAB 库。网页返回 HTTP 200，健康检查正常。对话请求未指定思考开关，返回独立思考段和正确的最终 JSON，正常停止。没有保存思考正文。

## 备份和恢复

Q4_K_M 原件仍在 [/opt/llama/models/](/opt/llama/models/)。[Data 盘独立备份](/media/__LOCAL_USER__/Data/backup/llama.cpp/before-iq4-xs-20261214-105003/) 包含两片旧权重、原 model.ini、用户服务及全部旧配置。权重读取校验与上次安装记录、复制时源文件哈希一致。[备份清单](backup.sha256) 可核查。

[本地回退说明](/home/benchmark/.local/state/llama.cpp/before-iq4-xs-20261214-105003/README.md) 和 [回退脚本](/home/benchmark/.local/state/llama.cpp/before-iq4-xs-20261214-105003/rollback.sh) 另存于用户状态目录。本次完成了回退文件与配置预检，未实际执行回退。

[安装日志](activation.log) · [权重复制日志](stage.log) · [配置差异](preset.diff) · [两种量化质量对比](../iq4-xs-quality/README.md)
