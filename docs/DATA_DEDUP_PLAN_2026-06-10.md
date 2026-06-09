# Data Dedup Plan, 2026-06-10

## Scope

本轮只处理 `data/bass_audio_pool_2026_06_08` 与 `data/annotation_review` 之间的重复音频。目标是降低工作区体积，同时保护人工标注工作流。

已执行的动作是“移动到 `_artifact_archive/`”，不是删除。`data/annotation_review` 中的音频、`.sv` session、人工修订 CSV 和 benchmark 输出均未移动。

## Definitions

- `audio_files_scanned`：参与扫描的音频文件数，扩展名包括 `.wav`、`.flac`、`.mp3`、`.aif`、`.aiff`。
- `hashed_files`：实际计算 SHA-256 的文件数。脚本先按文件大小预筛，只有同大小候选才需要算哈希。
- `duplicate_hash_group`：至少两个音频文件拥有同一个 SHA-256，说明内容逐字节一致。
- `parent_has_sv`：该音频所在目录是否存在 Sonic Visualiser `.sv` session。
- `source_pool_archive_candidate`：位于 `data/bass_audio_pool_2026_06_08`，并且在 `data/annotation_review` 中已有同哈希副本的音频。
- `duplicate_audio_size_excluding_one_per_group`：每个重复组保留一个副本后，其余副本的总体积估计。

## Evidence

新增只读脚本：

- `scripts/build_data_dedup_plan.py`

输出目录：

- `reports/data_dedup_plan_2026_06_10/`

扫描结果：

| metric | value |
|---|---:|
| scanned audio files | 142 |
| hashed files | 134 |
| hashed size | 6583.928MB |
| duplicate hash groups | 54 |
| duplicate rows | 111 |
| source pool archive candidates | 54 |
| source pool archive candidate size | 3288.539MB |

候选分布：

| source pool subdir | candidates | size |
|---|---:|---:|
| `telefunken_bass_di` | 53 | about 3287.0MB |
| `idmt_single_track` | 1 | about 1.6MB |

按 annotation 副本是否已有 `.sv`：

| annotation duplicate state | candidates | size |
|---|---:|---:|
| duplicate points to annotation folder with `.sv` | 6 | 183.8MB |
| duplicate points to annotation folder without `.sv` | 48 | 3104.7MB |

Sonic Visualiser `.sv` session 是 BZip2 压缩 XML。解压后可见已标注 session 的主音频引用指向 `data/annotation_review/.../audio.wav` 或 `idmt_005_normal_review.wav`，而不是 source pool 路径。因此归档 source pool 副本不会破坏这些 session 的音频引用。

## Executed

dry-run manifest：

- `reports/data_dedup_plan_2026_06_10/source_pool_duplicate_archive_dry_run_manifest.csv`

execute manifest：

- `reports/data_dedup_plan_2026_06_10/source_pool_duplicate_archive_execute_manifest.csv`

执行结果：

| action | files | status |
|---|---:|---|
| move source-pool duplicate audio to `_artifact_archive/` | 54 | `moved=54` |

执行后体积：

| path | before | after |
|---|---:|---:|
| `data/` | 13.193GB | 9.982GB |
| `data/bass_audio_pool_2026_06_08` | about 3.345GB | 56.5MB |
| `data/annotation_review` | 3.312GB | 3.312GB |
| `_artifact_archive/` | 3.999GB | 7.211GB |

执行后已检查 001、003、004、005 TELEFUNKEN 和 IDMT 005 的代表性 `audio.wav` / `.sv` 文件仍存在。

## Remaining Work

下一步数据侧不要继续凭体积移动。剩余大头是：

- `data/annotation_review`：人工标注工作区，必须保留。
- `data/raw`：核心 benchmark 原始数据，必须保留。
- 多个 `data/synth_modo_*`：可再生成，但只有在确认 generator、manifest、seed 和当前报告引用关系后再归档。
- `_artifact_archive/`：当前是可回滚归档区，短期不要删除。
