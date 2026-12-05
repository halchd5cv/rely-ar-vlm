# Probe 1 Online: true chunked StreamingZeroProbe

| Setting | Correct / Total | Acc | Cold Req (ms) | Warm Req (ms) | Decode (ms) | Cold Enc (ms) | KV (MiB) | Peak GPU (MiB) | OOM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cap1900` | 48 / 96 | 0.500 | 1284.7 | 256.6 | 238.5 | 1026.8 | 123.9 | 16359.6 | 0 |
| `Full` | 49 / 96 | 0.510 | 1852.0 | - | 867.6 | 820.2 | 435.6 | 17780.0 | 0 |
