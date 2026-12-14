# 旧源码和编译产物清理

2026-12-14 已将两个旧工作树的本地改动推送到 GitHub，并从远端重新拉取、比对提交树和全部归档文件的 SHA-256。

| 本地工作树 | GitHub 分支 | 提交 | 回读文件数 |
|---|---|---|---:|
| `llama-110` | [archive/llama-110](https://github.com/pbpf/llama.cpp/tree/archive/llama-110) | `ece5fbb` | 1 |
| `llama-111` | [archive/llama-111](https://github.com/pbpf/llama.cpp/tree/archive/llama-111) | `176bc7c` | 11 |

两工作树及本地构建目录合计释放约 1.52 GiB。归档包括 n-gram 诊断、CPU MoE 调优脚本、历史结果、配置备份和手写的 `build.sh`。[归档文件清单](archive.json) · [远端回读与删除记录](retry2.log)

此前清理了已随 `qwen4-1660ti-poll1` 提交发布的上游工作树文件和 6 个旧构建目录，另释放约 0.79 GiB。早期回退档案和仍被本机构建引用的 Git 元数据全部保留。 [清理记录](cleaned.log)
