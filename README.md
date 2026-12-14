# Qwen4 · GTX 1660 Ti 上的 17 份 Nsight Systems 时间线

这里保存 15 份早期 CPU 和 CUDA 对照、2 份后续 IQ4_XS 预填充分析。逐项事件数量和原始 SQLite 指纹见 [profiles.tsv](profiles.tsv)。[实验记录](https://github.com/pbpf/llama.cpp/tree/archive/qwen4-1660ti-records/llama-cuda-perf) 中还保留了逐轮数据和文本摘要。

每份压缩文件包含 NVTX、CUDA Graph 和 CUPTI 活动表的全部事件行，内核和 API 名称通过 StringIds 关联。时间单位为 ns。过滤主机环境、进程元数据、内存地址字段及无关字符串。文件按表逐行保存 JSON，整数时间和部分 ID 采用相邻行差值编码。已对 17 份文件执行还原并核对全部保留字段。

## 还原

需要 Python 3.10 或以上和 zstd。输出文件必须尚未创建。

```bash
sha256sum -c SHA256SUMS
python3 restore.py iq4-pp305/profile-1280-32-guard.jsonl.zst guard.sqlite
sqlite3 guard.sqlite 'SELECT text, (end-start)/1e6 AS ms FROM NVTX_EVENTS'
```

可将还原的数据库按原名放回实验记录目录，使用 [timeline.py](https://github.com/pbpf/llama.cpp/blob/archive/qwen4-1660ti-records/llama-cuda-perf/iq4-pp305/timeline.py) 查询 H2D、MMQ 和注意力内核等累计耗时。不同流的事件会重叠。
