# Cleanup Phase 1 Plan, 2026-06-10

## Scope

Phase 1 只处理 registry 已标记为 `archive`、`reproducible` 或 `discardable` 的 artifact。目标是减少工作区噪音，不改变当前算法主线。

本阶段默认动作是移动到 `_artifact_archive/`，不是删除。移动前后都要保留 manifest。

## Generated Inputs

Registry directory:

- `reports/project_environment_registry_2026_06_10/`

Candidate lists:

| file | artifacts | size |
|---|---:|---:|
| `phase1_result_archive_candidates.csv` | 953 | 3363.3MB |
| `phase1_data_archive_candidates.csv` | 27 | 7109.1MB |
| `phase1_model_archive_candidates.csv` | 23 | 731.8MB |

Dry-run manifests:

- `phase1_result_archive_dry_run_manifest.csv`
- `phase1_data_archive_dry_run_manifest.csv`
- `phase1_model_archive_dry_run_manifest.csv`

Dry-run result: all planned paths were present.

## Archive Tool

新增脚本：

- `scripts/archive_project_artifacts.py`

Default mode is dry-run. It only moves files/directories when `--execute` is passed.

It validates that every source path resolves inside the workspace root before planning or moving.

## Recommended Execution Order

### Step 1: Results

Safest first step. These are generated experiment outputs.

Dry-run:

```powershell
.\.conda\bass-pitch-ml\python.exe .\scripts\archive_project_artifacts.py .\reports\project_environment_registry_2026_06_10\phase1_result_archive_candidates.csv --archive-root .\_artifact_archive --manifest .\reports\project_environment_registry_2026_06_10\phase1_result_archive_dry_run_manifest.csv
```

Execute when ready:

```powershell
.\.conda\bass-pitch-ml\python.exe .\scripts\archive_project_artifacts.py .\reports\project_environment_registry_2026_06_10\phase1_result_archive_candidates.csv --archive-root .\_artifact_archive --manifest .\reports\project_environment_registry_2026_06_10\phase1_result_archive_execute_manifest.csv --execute
```

Expected active-workspace reduction: about `3.36GB`.

### Step 2: Models

Do after results. These are more likely to be referenced by old scripts, but registry marks only `archive` status models.

Dry-run:

```powershell
.\.conda\bass-pitch-ml\python.exe .\scripts\archive_project_artifacts.py .\reports\project_environment_registry_2026_06_10\phase1_model_archive_candidates.csv --archive-root .\_artifact_archive --manifest .\reports\project_environment_registry_2026_06_10\phase1_model_archive_dry_run_manifest.csv
```

Execute when ready:

```powershell
.\.conda\bass-pitch-ml\python.exe .\scripts\archive_project_artifacts.py .\reports\project_environment_registry_2026_06_10\phase1_model_archive_candidates.csv --archive-root .\_artifact_archive --manifest .\reports\project_environment_registry_2026_06_10\phase1_model_archive_execute_manifest.csv --execute
```

Expected active-workspace reduction: about `0.73GB`.

### Step 3: Data

Most valuable but highest risk. Do not execute blindly.

This list includes:

- source/download pools, especially `data/bass_audio_pool_2026_06_08`
- generated MODO/synthetic audio
- generated degraded audio
- smoke datasets

Dry-run:

```powershell
.\.conda\bass-pitch-ml\python.exe .\scripts\archive_project_artifacts.py .\reports\project_environment_registry_2026_06_10\phase1_data_archive_candidates.csv --archive-root .\_artifact_archive --manifest .\reports\project_environment_registry_2026_06_10\phase1_data_archive_dry_run_manifest.csv
```

Execute only after checking the CSV:

```powershell
.\.conda\bass-pitch-ml\python.exe .\scripts\archive_project_artifacts.py .\reports\project_environment_registry_2026_06_10\phase1_data_archive_candidates.csv --archive-root .\_artifact_archive --manifest .\reports\project_environment_registry_2026_06_10\phase1_data_archive_execute_manifest.csv --execute
```

Expected active-workspace reduction: about `7.11GB`.

## Do Not Move In Phase 1

- `data/annotation_review` directories with `.sv` sessions.
- `data/raw`.
- current line-in evaluation data.
- active/candidate models listed in `docs/CURRENT_MAINLINE.md`.
- latest 2026-06-09 new-base evaluation results until their report is no longer active.
- source code, tests, and current docs.

## After Moving

Run the registry again:

```powershell
.\.conda\bass-pitch-ml\python.exe .\scripts\build_project_environment_registry.py --out-dir .\reports\project_environment_registry_after_phase1
```

Then verify at least one current full-suite command still loads required models/manifests before deleting `_artifact_archive`.

## Recommendation

Start with Step 1 only. Moving old `results/` gives the cleanest workspace improvement with the least risk. Data cleanup should wait until TELEFUNKEN annotation workflow is fully separated into:

- source audio pool
- active annotation sessions
- generated model annotations
- training manifests

## Executed, 2026-06-10

已经执行 Phase 1 中低风险的两部分：`results/` 旧结果归档和 `models/` 旧模型归档。`data/` 没有移动。

执行记录：

| area | candidates | manifest | status |
|---|---:|---|---|
| `results/` | 953 | `reports/project_environment_registry_2026_06_10/phase1_result_archive_execute_manifest.csv` | `moved=953`, written `2026-06-10 00:26:57` |
| `models/` | 23 | `reports/project_environment_registry_2026_06_10/phase1_model_archive_execute_manifest.csv` | `moved=23`, written `2026-06-10 00:27:09` |

归档目标：

- `_artifact_archive/results/...`
- `_artifact_archive/models/...`

执行后复扫 registry：

- `reports/project_environment_registry_after_phase1_results_models_2026_06_10/`

执行前后体积变化：

| area | before | after | active workspace reduction |
|---|---:|---:|---:|
| `results/` | 4.059GB | 0.775GB | about 3.28GB |
| `models/` | 2.034GB | 1.319GB | about 0.72GB |
| `_artifact_archive/` | 0GB | 3.999GB | archive only, not deleted |
| `data/` | 13.193GB | 13.193GB | unchanged |

执行后保护对象检查通过：

- `models/blind_onset_detector_v1.joblib`
- `models/onset_suppressor_telefunken001_w025_v1.joblib`
- `models/onset_suppressor_telefunken001_004_noisei_v1.joblib`
- `models/base_onset_cwsi_candidate_v1_2026_06_09.joblib`
- `models/onset_suppressor_newbase_cwsi_candidate_v1_2026_06_09.joblib`
- `models/pitch_candidate_scorer_mainline_decay_aware_v1.joblib`
- `models/pitch_candidate_ranker_local_ioi_v2.joblib`
- `results/idmt_normal_newbase_newsupp_keep005_2026_06_09`
- `results/idmt_all_newbase_newsupp_keep005_2026_06_09`

当前复扫摘要：

| area | active/candidate/diagnostic artifacts left | size left |
|---|---:|---:|
| `results/` | 235 dirs | 793.5MB |
| `models/` | 60 files | 1350.7MB |
| `data/` | 84 artifacts | 13509.7MB |

下一步不要直接执行 `phase1_data_archive_candidates.csv`。数据目录里包含人工标注工作流，应该先做 TELEFUNKEN 去重计划：保留含 `.sv` 的 annotation session，把未标注源音频池改成 manifest/link 指向，再决定是否移动 `data/bass_audio_pool_2026_06_08` 和可再生成的 MODO wav。

## Data Dedup Executed, 2026-06-10

已按 `docs/DATA_DEDUP_PLAN_2026-06-10.md` 执行一个更窄范围的数据去重：只移动 `data/bass_audio_pool_2026_06_08` 中与 `data/annotation_review` 逐字节重复的 source-pool 音频副本。

依据：

- `scripts/build_data_dedup_plan.py`
- `reports/data_dedup_plan_2026_06_10/source_pool_archive_candidates.csv`
- SHA-256 duplicate groups confirmed exact audio duplicates.
- 已解压抽查 `.sv` session，主音频引用指向 `data/annotation_review/...`，不是 source pool 路径。

执行记录：

| action | candidates | manifest | status |
|---|---:|---|---|
| source-pool duplicate audio archive | 54 | `reports/data_dedup_plan_2026_06_10/source_pool_duplicate_archive_execute_manifest.csv` | `moved=54` |

执行后：

| path | after |
|---|---:|
| `data/` | 9.982GB |
| `data/bass_audio_pool_2026_06_08` | 56.5MB |
| `data/annotation_review` | 3.312GB, unchanged |
| `_artifact_archive/` | 7.211GB |

仍未执行：

- `phase1_data_archive_candidates.csv` 的大范围数据归档。
- `data/annotation_review` 内任何音频或 `.sv` session 移动。
- `data/raw` 移动。
- MODO synthetic wav 归档。
