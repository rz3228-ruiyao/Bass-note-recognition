# Project Environment Audit, 2026-06-10

## Summary

当前项目臃肿的核心不是 Git 分支，而是单个 `main` 工作区里堆积了大量未跟踪的数据、实验结果、模型和一次性脚本。当前本地 Git 只有 `main` 和 `origin/main`，但工作区中大部分有效项目资产都没有进入 Git 管理；这会让“当前主线是什么、哪些实验还能复现、哪些文件能删”变得越来越模糊。

按体积看，主要负担为：

| area | files | size |
|---|---:|---:|
| `data/` | 6941 | 13.19GB |
| `results/` | 9513 | 4.06GB |
| `.conda/` | 51801 | 2.74GB |
| `models/` | 83 | 2.03GB |
| `.git/` | 7204 | 56MB |
| `external/` | 1022 | 33MB |
| `scripts/` | 245 | 4.1MB |
| `docs/` | 82 | 0.8MB |

结论：磁盘层面的第一优先级是 `data`、`results`、`models`；维护复杂度层面的第一优先级是 `scripts` 和 `models` 的命名/归档；版本管理层面的第一优先级是把当前主线代码和文档纳入 Git，避免继续在未跟踪状态下演化。

## Git Hygiene

现状：

- 当前只有一个本地分支：`main`。
- `main` 仍基本停在初始提交。
- 大量项目代码、文档、数据 manifest、实验脚本和测试文件处于 untracked 状态。
- 已修改但未提交的 tracked 文件包括 `.gitignore`、`pyproject.toml`、若干 `scripts/`、`src/bass_pitch/benchmark.py`、`src/bass_pitch/verifier.py`、测试文件等。

风险：

- 无法清楚地区分“主线代码”和“临时实验代码”。
- 清理时容易误删尚未提交的有效实现。
- 复现实验依赖散落在 untracked 文件里，后续换机器或回滚会很痛。

建议：

1. 先做一次 Git 整理，不急着删大文件。
2. 把 `src/`、`tests/`、主线 `scripts/`、核心 `docs/`、小型 manifest 进入 Git。
3. 继续忽略 `results/`、大音频、`.joblib`，但用 manifest / registry 记录它们。
4. 为大模型和大结果建立 `artifact_registry.csv`，只记录路径、用途、状态、是否可再生成。

## Data

`data/` 是最大来源，约 `13.19GB`。

最大目录：

| path | size |
|---|---:|
| `data/bass_audio_pool_2026_06_08` | 3345MB |
| `data/annotation_review` | 3311.7MB |
| `data/raw` | 2822.3MB |
| `data/synth_modo_bass_big` | 773.3MB |
| `data/synth_modo_bass_big20` | 766MB |
| `data/synth_modo_bass` | 275.4MB |
| `data/synth_modo_real_midi_detached_v1` | 201.2MB |
| `data/synth_modo_real_midi_detached_stop_v1` | 199.7MB |
| `data/synth_modo_real_midi_detached30_stop_shortks_v1` | 199.7MB |
| `data/synth_modo_real_midi_v1` | 199.5MB |
| `data/line_in_degraded` | 198MB |
| `data/line_in` | 162.8MB |

关键发现：

- `data/annotation_review` 中有 `54` 个音频文件，约 `3.21GB`。
- `data/bass_audio_pool_2026_06_08` 中存在大量与 `annotation_review` 同尺寸的 TELEFUNKEN DI 音频，基本可以判断为下载池和标注工作区的重复保存。
- `annotation_review/telefunken_bass_di_2026_06_08` 中多数目录只有音频和元数据，没有 `.sv` session；真正人工标注过的当前主要是 001/003/004/005 等少数目录。
- MODO 合成数据存在多轮相近版本，尤其 `synth_modo_bass_big` 与 `synth_modo_bass_big20` 合计约 `1.54GB`。

建议分级：

| action | candidates | note |
|---|---|---|
| keep active | `annotation_review` 中含 `.sv` 的目录、IDMT raw、当前 full-suite manifest、当前 line-in 数据 | 人工标注和核心评估不可丢。 |
| archive outside repo | `bass_audio_pool_2026_06_08`、未标注 TELEFUNKEN 原始池、旧 MODO 大合成集 | 适合移到 `archive/` 或外部盘。 |
| regeneratable | 多数 `synth_modo_*`、degraded audio | 保留 generator + manifest + seed，比保留全部 wav 更清爽。 |
| delete only after registry | smoke 数据、过期窗口 sweep、失败实验数据 | 先登记再删，避免误删唯一复现材料。 |

## Results

`results/` 约 `4.06GB`，共有 `1188` 个实验目录。这是最明显的“实验残留”。

最大目录：

| path | size |
|---|---:|
| `results/external_mt3_infer_checkpoints` | 710.9MB |
| `results/score_window_pitch_sweep_normal` | 97.6MB |
| `results/real_suite_2026_05_26` | 89.8MB |
| `results/window_algorithm_grid_modo_fast_until_next_v1` | 71.4MB |
| `results/dynamic_windows_modo_fast_v3` | 55.7MB |
| `results/a2m_style_postprocess_2026_05_26` | 53.7MB |
| `results/dynamic_windows_modo_window_gap20_v1` | 53.2MB |
| `results/dynamic_windows_modo_window_sweep_v2` | 52.6MB |
| `results/dynamic_windows_modo_fast_v2` | 50.2MB |
| `results/local_candidate_ranker_v3_a2m_2026_05_26` | 47.8MB |

高频实验族：

| family | dirs |
|---|---:|
| `blind_staged_recog*` | 55 |
| `technique_pitch_modo*` | 45 |
| `fullsuite_microbatch_release*` | 40 |
| `technique_pitch_recog*` | 37 |
| `recog_test_2*` | 35 |
| `recog_test_3*` | 35 |
| `fullsuite_event_selector*` | 34 |
| `round1_recog2_ml*` | 26 |
| `microbatch_note_count*` | 21 |

建议：

1. `results/active/`：只保留最近主线对照、最近一轮全量 benchmark、当前错误分桶。
2. `results/archive/` 或外部 `artifact_archive/`：移动旧 sweep、旧窗口实验、旧候选分支全量结果。
3. `results/index.csv`：记录每个 result dir 的 `date, branch, dataset, status, report, keep_reason, reproducible_command`。
4. 对已经写入报告且可复现的结果，只保留 `summary.csv/json`、bucket summary、关键 case CSV；删除大体积 prediction 明细前先确认报告不再依赖它们。

## Models

`models/` 约 `2.03GB`，其中模型数量不算夸张，但实验模型没有清晰状态标签。

按族群统计：

| group | files | size | largest |
|---|---:|---:|---|
| `microbatch` | 26 | 951.3MB | `microbatch_count_guitar_w010_balanced64_2026_05_26.joblib` |
| `onset_suppressor` | 12 | 217.2MB | `onset_suppressor_newbase_cwsi_candidate_v1_2026_06_09.joblib` |
| `pitch_candidate` | 4 | 202.3MB | `pitch_candidate_scorer_mainline_decay_aware_v1.joblib` |
| `onset_pair` | 6 | 103.3MB | `onset_pair_policy_selector_oldsupp_modo_pairs_v1.joblib` |
| `onset_event_selector` | 8 | 51.7MB | `onset_event_selector_stagedlabels_oldprop070_rfscore_hardneg_no_recog2_v1.joblib` |
| `local_candidate` | 4 | 47.3MB | `local_candidate_ranker_v3_a2m_all_2026_05_26.joblib` |
| `blind_onset` | 6 | 6.1MB | `blind_onset_detector_real_aug_no_recog2_v1.joblib` |

建议保留 active 模型：

- `blind_onset_detector_v1.joblib`
- `onset_suppressor_telefunken001_w025_v1.joblib`
- `onset_suppressor_telefunken001_004_noisei_v1.joblib` 作为 high-precision/noise-aware 对照分支
- `base_onset_cwsi_candidate_v1_2026_06_09.joblib` 作为 diagnostic/feature branch
- `onset_suppressor_newbase_cwsi_candidate_v1_2026_06_09.joblib` 作为 paired diagnostic branch
- 当前 pitch 主线需要的 pitch/rerank 模型，若运行路径实际引用

建议归档模型：

- 大量 `microbatch_note_count_*` 变体，只保留最优/代表性/报告引用的少数模型。
- `native` TELEFUNKEN suppressor 版本：文档已明确不进主线，可归档。
- 失败或已被报告否定的 pairwise/event selector 变体，可归档到 `models/archive/` 或外部 artifact store。

## Scripts And Source

`scripts/` 体积很小，但维护复杂度高：

| prefix | count | lines |
|---|---:|---:|
| `benchmark_*` | 35 | 22655 |
| `analyze_*` | 22 | 8355 |
| `build_*` | 12 | 3578 |
| `train_*` | 11 | 6748 |
| `generate_*` | 9 | 3563 |

最长脚本：

- `benchmark_blind_continuous_staged.py`: 3394 lines
- `benchmark_score_window.py`: 2495 lines
- `benchmark_a2m_teacher_features.py`: 1439 lines
- `benchmark_a2m_overlap_threshold_diagnostics.py`: 1276 lines
- `benchmark_blind_microbatch.py`: 1010 lines

`src/bass_pitch` 中也有两个高复杂度模块：

- `technique.py`: 2090 lines
- `onset_suppressor.py`: 1071 lines

建议：

1. 不以体积为理由删脚本；脚本体积只有 `4.1MB`。
2. 先把脚本按状态分类：`mainline`, `training`, `analysis`, `oneoff`, `archive`.
3. 建议建立 `scripts/README.md` 或 `docs/SCRIPT_INDEX.md`，说明当前推荐入口：
   - staged full benchmark
   - annotated onset session benchmark
   - revised onset manifest builder
   - FP bucket analysis
   - current training scripts
4. 对 1000+ 行脚本不要急着拆，先固定 CLI 和 regression tests；否则容易破坏已有实验复现。

## Docs

`docs/` 不是磁盘问题，主要是认知噪音问题。2026-06-10 已按“只保留长期维护文档”的口径清理：

- 删除旧专题实验报告 `80` 个。
- `TECHNICAL_ROUTE.md` 从约 `190KB` 缩短为约 `6KB` 核心路线。
- 新增 `USER_REQUIREMENTS.md` 记录用户长期要求和 Server 酱通知约定。
- 新增 `DOCS_INDEX.md` 作为当前文档索引。

当前保留：

- `TECHNICAL_ROUTE.md`
- `CURRENT_MAINLINE.md`
- `USER_REQUIREMENTS.md`
- `DOCS_INDEX.md`
- `ONSET_MANUAL_LABEL_SCHEMA_2026-06-09.md`
- `PROJECT_ENVIRONMENT_AUDIT_2026-06-10.md`
- `CLEANUP_PHASE1_PLAN_2026-06-10.md`
- `DATA_DEDUP_PLAN_2026-06-10.md`

后续规则：单轮实验报告默认不再长期留在 `docs/`；关键结论提炼进 `TECHNICAL_ROUTE.md` 或 `CURRENT_MAINLINE.md`。

## Quick Wins

不动算法、不伤复现的低风险清理：

1. 删除缓存类：`.pytest_cache/`、`scripts/__pycache__/`、`.codex_tmp/`。预计收益约 `11MB`，主要是清爽。
2. 将 `results/external_mt3_infer_checkpoints` 移到外部 archive。预计收益 `710.9MB`。
3. 将旧 window sweep / dynamic window result 目录归档。预计收益数百 MB。
4. 将 `bass_audio_pool_2026_06_08` 与 `annotation_review` 去重，只保留一个音频源，标注目录用相对链接或 manifest 指向原始池。预计收益最高约 `3GB`。
5. 将 MODO 大合成旧版本归档，保留 generator、manifest 和当前验证集。预计收益 `1-2GB`。
6. 模型只保留 active + last-best + report-referenced，其余移动到 `models/archive/` 或外部。预计收益 `0.5-1GB`。

## Recommended Cleanup Policy

建议以后每个 artifact 带一个状态：

- `active`: 当前主线运行必须用。
- `candidate`: 最近仍在比较的候选。
- `diagnostic`: 不进主线，但用于分析/特征来源。
- `reproducible`: 已有脚本和 manifest 可再生成，不必长期保留大文件。
- `archived`: 不在工作区中，仅外部保存。
- `discardable`: 可删除。

建议目录：

```text
docs/
  CURRENT_MAINLINE.md
  TECHNICAL_ROUTE.md
  audits/

results/
  active/
  candidates/
  archive_index.csv

models/
  active/
  candidates/
  archive_index.csv

data/
  raw/
  annotation_review/
  manifests/
  generated/
  archive_index.csv
```

实际移动目录前，先生成三个索引文件：

- `data/artifact_index.csv`
- `models/model_registry.csv`
- `results/result_registry.csv`

每行至少包含：`path,status,size_mb,created_at,report_ref,command_ref,keep_reason,can_regenerate`。

## Recommended Order

1. 先固化 Git：提交当前主线代码、文档、测试、小 manifest。
2. 生成 artifact registry，不删除任何东西。
3. 把 `results` 中已报告且可复现的旧实验移动到 archive。
4. 去重 TELEFUNKEN audio pool 和 annotation review。
5. 清理模型，只保留 active/candidate/diagnostic。
6. 最后再拆脚本或重构代码。

不要反过来先删文件。当前最大风险不是磁盘，而是主线边界不清；如果先删，容易把唯一能解释某个实验结论的明细删掉。

## Registry Generated

已新增可重复扫描脚本：`scripts/build_project_environment_registry.py`。

当前 registry 输出位于 `reports/project_environment_registry_2026_06_10/`：

- `data_artifact_index.csv`
- `model_registry.csv`
- `result_registry.csv`
- `summary.json`

本次保守分类结果：

| area | status | artifacts | size |
|---|---|---:|---:|
| data | active | 53 | 6344.0MB |
| data | archive | 3 | 3608.3MB |
| data | reproducible | 19 | 3432.4MB |
| data | discardable | 5 | 68.4MB |
| models | active | 7 | 251.1MB |
| models | diagnostic | 28 | 488.3MB |
| models | candidate | 25 | 611.2MB |
| models | archive | 23 | 731.8MB |
| results | candidate | 65 | 148.7MB |
| results | diagnostic | 170 | 644.2MB |
| results | archive | 905 | 3336.7MB |
| results | discardable | 48 | 26.7MB |

这不是删除清单，而是清理优先级。下一步可以先移动 `results/archive` 和 `results/discardable` 状态项到外部 archive；再处理 `data/bass_audio_pool_2026_06_08` 与 `annotation_review` 的重复音频。

新增 Phase 1 执行计划：`docs/CLEANUP_PHASE1_PLAN_2026-06-10.md`。同时新增 dry-run-only-by-default 归档工具：`scripts/archive_project_artifacts.py`。三张 Phase 1 候选表已导出，并完成 dry-run：

- `phase1_result_archive_candidates.csv`: `953` 项，约 `3363.3MB`
- `phase1_data_archive_candidates.csv`: `27` 项，约 `7109.1MB`
- `phase1_model_archive_candidates.csv`: `23` 项，约 `731.8MB`

dry-run manifest 均写入 `reports/project_environment_registry_2026_06_10/`，所有候选路径状态为 `planned`。

## Phase 1 Results/Models Archive Executed

已按 `docs/CLEANUP_PHASE1_PLAN_2026-06-10.md` 执行低风险归档：

- `results/`：`953` 个旧结果目录/文件移动到 `_artifact_archive/results/`，manifest 为 `reports/project_environment_registry_2026_06_10/phase1_result_archive_execute_manifest.csv`。
- `models/`：`23` 个旧模型移动到 `_artifact_archive/models/`，manifest 为 `reports/project_environment_registry_2026_06_10/phase1_model_archive_execute_manifest.csv`。
- `data/`：未移动，仍保持原状。

执行后复扫 registry 位于：

- `reports/project_environment_registry_after_phase1_results_models_2026_06_10/`

执行后工作区体积：

| area | files | size |
|---|---:|---:|
| `data/` | 6941 | 13.193GB |
| `results/` | 2400 | 0.775GB |
| `models/` | 60 | 1.319GB |
| `_artifact_archive/` | 7136 | 3.999GB |

执行后主线保护对象已检查仍存在，包括当前 onset detector、TELEFUNKEN suppressor 分支、pitch scorer/ranker，以及最新 `idmt_normal` / `idmt_all` new-base evaluation 结果。

因此当前状态是：结果和旧模型已经瘦身，数据目录仍是主要体积来源；下一步清理应聚焦 TELEFUNKEN 源音频池与 annotation workspace 的去重，而不是继续移动模型或结果。

## Source Pool Dedup Executed

已新增并执行数据去重计划：`docs/DATA_DEDUP_PLAN_2026-06-10.md`。

新增脚本：

- `scripts/build_data_dedup_plan.py`

输出目录：

- `reports/data_dedup_plan_2026_06_10/`

本轮只移动 `data/bass_audio_pool_2026_06_08` 中与 `data/annotation_review` 逐字节重复的 source-pool 音频副本：

- SHA-256 重复组：`54`
- source-pool archive candidates：`54`
- 归档体积：约 `3288.5MB`
- execute manifest：`reports/data_dedup_plan_2026_06_10/source_pool_duplicate_archive_execute_manifest.csv`

执行后：

| area | files | size |
|---|---:|---:|
| `data/` | 6887 | 9.982GB |
| `data/bass_audio_pool_2026_06_08` | 41 | 56.5MB |
| `data/annotation_review` | 401 | 3.234GB |
| `_artifact_archive/` | 7190 | 7.211GB |

已检查代表性人工标注对象仍存在：TELEFUNKEN 001/003/004/005 和 IDMT 005 的 annotation 音频与 `.sv` session 均保留。`data/raw` 和 `data/annotation_review` 没有移动。

复扫 registry：

- `reports/project_environment_registry_after_phase1_plus_source_dedup_2026_06_10/`

剩余数据清理应只针对可再生成的 `data/synth_modo_*` 和 generated degraded audio，且必须先确认 generator、manifest、seed 与报告引用关系。
