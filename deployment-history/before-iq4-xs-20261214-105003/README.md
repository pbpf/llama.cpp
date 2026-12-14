# Qwen4-35B-A3B 的 Q4_K_M 回退

旧配置和原先的 systemd 单元位于 [previous](previous/)。旧权重保留在 `/opt/llama/models/`，另外两片独立备份位于 [/media/__LOCAL_USER__/Data/backup/llama.cpp/before-iq4-xs-20261214-105003/models](/media/__LOCAL_USER__/Data/backup/llama.cpp/before-iq4-xs-20261214-105003/models/)。备份的权重和配置使用 [SHA-256 清单](backup.sha256) 校验。

在 IQ4_XS 服务正常运行、配置未被再次修改且没有任务时，以 __LOCAL_USER__ 身份执行以下命令即可恢复 Q4_K_M。脚本校验旧权重，检查配置与空闲状态，恢复旧预设，移除本次增加的服务配置，并重启路由后加载旧模型进行检查。保留两套权重。

```bash
bash "/home/benchmark/.local/state/llama.cpp/before-iq4-xs-20261214-105003/rollback.sh"
```

如日后更换整个 `/opt/llama/lib`，请保留 `/opt/llama/lib/llama.cpp/models/` 下的 IQ4_XS 权重。此处存放回退用的配置和脚本，8081 运行时不依赖本目录或 Data 盘。
