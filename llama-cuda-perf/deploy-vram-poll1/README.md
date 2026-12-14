# Qwen4-35B-A3B 网页服务安装记录

2026-12-14 安装完成。正式路由位于 [本机 8081](http://127.0.0.1:8081/)。[源码分支](https://github.com/pbpf/llama.cpp/tree/qwen4-1660ti-poll1) 的源码末提交为 bf62c20，连同[使用说明及复现脚本](../llama.cpp-qwen4-1660ti/docs/qwen4-1660ti/README.md) 共 7 个提交。已核验远端 HEAD 为 0eb81ea9042cf0c3f62b26565283dd688bca5851。上游和 fork 的默认分支均未改动。

## 运行文件和配置

- /opt/llama/bin 内 17 个正式入口、23 个配套工具、1 个后端测试程序。23 个旧工具使用同一分支的源代码和新的动态库重新编译。bin 和 lib 内软链接均为零，动态库的兼容名称在同一安装目录内使用硬链接，所有文件均留在本机 /opt/llama。旧 CUDA 副本已备份，实际加载 CUDA 13.0。没有对 MATLAB 的依赖。
- /opt/llama/include 由 root 管理，本会话没有写权限。23 个新头文件安装在 /opt/llama/lib/llama.cpp/include，CMake 和 pkg-config 均指向该目录。[编译运行验证](sdk-check.log) 已通过。手工编译请使用 pkg-config 或新的头文件目录。
- 保留原有两片正式 GGUF，第一片是 MTP 已更新的新权重，第二片未换。服务保持单步解码。仅修改 model.ini 的目标预设和注释，[差异](preset.diff) 包含 896 MiB 专家缓存、8 个批量线程、两项轮询为 1。新增 [80-vram-poll1.conf](80-vram-poll1.conf) 启用掩码分配优化和 32 MiB 预取。该环境由路由进程及子进程继承，只验证了目标模型。
- release.sha256 是安装清单。服务可执行文件沿用上游启动器，因此 --version 仍显示 7de1119，改动落在实际载入的后端和 libllama 中。对照 [独立试验的哈希](../tg-vram-study/audit.log) 和 [正式版本实际映射](verify-production.json) 可辨别版本。

## 验收

网站 HTTP 200，正式服务子进程实参、环境、两片权重和库路径均通过检查。预热后跑 440、69、69、16384 个输入 token，每次输出 192 个。四个输出哈希均匹配 poll1-new2，长提示 PP 264.06、TG 29.59 token/s。整卡峰值 5850 MiB。验收后回到空闲状态。此前独立进程三轮的 PP 与 TG 汇总为 264.15 和 30.17，同时超过 260 和 30 的轮次是 2/3。

[原始验收](verify-production.json) · [安装清单](release.sha256) · [独立试验](../tg-vram-study/README.md) · [Git 推送记录](push-docs.log) · [独立启动脚本验证](public-check.log) · [网页录屏时间线](gif/clip01/timing.json)

## 备份与回滚

[安装前备份](/home/benchmark/.local/state/llama.cpp/before-vram-poll1-20261214-093252/) 保存旧入口、库、头文件、服务、配置、之前实体包及校验和。两片模型未改写。原有用户目录运行包也保留，便于恢复旧入口。回滚会恢复旧链接、旧库和 832 MiB 配置，撤掉此次添加的服务配置文件。未执行回滚。

在本目录运行以下命令可复查当前安装。

```bash
bash check-files.sh /opt/llama final
```

如需恢复，在路由空闲且安装文件和配置未被后续改动时，在本目录执行以下命令。

```bash
python3 -B deploy.py rollback
```
