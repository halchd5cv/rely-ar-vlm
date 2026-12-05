# Probe 1 Online: true chunked StreamingZeroProbe

| Setting | Correct / Total | Acc | Cold Req (ms) | Warm Req (ms) | Decode (ms) | Cold Enc (ms) | KV (MiB) | Peak GPU (MiB) | OOM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cap1900` | 52 / 96 | 0.542 | 2324.2 | 299.0 | 263.9 | 2024.6 | 137.9 | 16411.7 | 0 |
| `Full` | 54 / 96 | 0.562 | 3913.1 | - | 1893.0 | 1697.8 | 865.3 | 19615.6 | 0 |
