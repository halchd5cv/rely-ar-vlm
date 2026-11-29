# Context 采集过程清单与复现输入

九份历史候选/裁定中间清单原样纳入版本控制，保留文件名与内容，不用于新的训练或模型选型。最终评估入口仍只默认使用 `rely-ctx-indep-final.csv`；v3 与 final 的重复内容是历史裁定链的一部分。

| 文件 | 行数 | SHA-256 |
|---|---:|---|
| `rely-ctx-indep-strict.csv` | 169 | `e61b53709dc201580ec8b9fd8e8dfcb52d9a45eef9344b689eae9d128c9fb512` |
| `rely-ctx-indep-v1-keep.csv` | 85 | `16ae89b7ff2b5a5d12541e434c205905b7f6b45ff7bbfb1b35a9314bcdbaccdd` |
| `rely-ctx-indep-v1.csv` | 156 | `26d1c201a49ead314f0faf8d45d987971319f2e19c96f44a89d36335eacde9bf` |
| `rely-ctx-indep-v2-new.csv` | 125 | `c759e6d31cf19674109cdfddebbd1ebe697ceb8abf5cea29a4d8c48d82bd7183` |
| `rely-ctx-indep-v2-relaxed.csv` | 174 | `291807c18d83a2b2f65f8eca912b21d158e54e37b7501533b873612124bb92ce` |
| `rely-ctx-indep-v2-strict.csv` | 169 | `e61b53709dc201580ec8b9fd8e8dfcb52d9a45eef9344b689eae9d128c9fb512` |
| `rely-ctx-indep-v2.csv` | 210 | `74a933ac95884945cc4dd12bd4e316020ffcbf1c68d8df6299d94176c2c50466` |
| `rely-ctx-indep-v3-new.csv` | 22 | `19f307a28bd3a557316b827efcae83cee93464c2dd2f699844a734c7c07e8fd3` |
| `rely-ctx-indep-v3.csv` | 191 | `99e7cc3ef06f96233957fc56a26ccfa8f7a57c056098c5bba79f2fa49bcf63ae` |

训练清单属于外部输入：`rely-training-manifests-20261129.tar.gz`，SHA-256 `3cea326a09bedc240633696d34d31f21f35c753704b34460a587aea86491c688`。将其中两份 CSV 按归档路径放入本目录；训练原图和各历史集原图另行提供。本仓库不包含这些原图。

在数据齐备机器上，先查看 `python research/data/collect_context_test.py --help`。默认黑名单包括诊断 v1/v2、训练 HF/dual、Context v1/v2；若要继续采集，还应显式加入最终集等所有已使用数据，避免重复。示例（须事先放好清单与图片，不会在此次修复中执行采集）：

```bash
python research/data/collect_context_test.py \
  --manifest research/data/manifests/rely-ctx-next.csv --dataset-name rely-ctx-next \
  --data-root /root/autodl-tmp/datasets \
  --blacklist-manifest research/data/manifests/rely-diag-v1.csv \
  --blacklist-manifest research/data/manifests/rely-diag-v2.csv \
  --blacklist-manifest research/data/manifests/rely-train-hf-v1.csv \
  --blacklist-manifest research/data/manifests/rely-train-dual-v2.csv \
  --blacklist-manifest research/data/manifests/rely-ctx-indep-v1.csv \
  --blacklist-manifest research/data/manifests/rely-ctx-indep-v2.csv \
  --blacklist-manifest research/data/manifests/rely-ctx-indep-final.csv
```

图片分散在多个目录时追加 `--blacklist-data-root`。`--blacklist-manifest` 可重复传入，并替换默认清单集合；调用者须完整列出历史数据。缺失清单会汇总报错，每份成功加载的清单会打印哈希、来源和 dHash 数量；不跳过缺图检查。
