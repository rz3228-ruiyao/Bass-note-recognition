# Current Mainline, 2026-06-10

## Purpose

本文件只记录当前可执行主线和清理时必须保护的资产。历史专题实验报告已清理；长期结论只保留在 `docs/TECHNICAL_ROUTE.md`、`docs/CURRENT_MAINLINE.md` 和必要的标注/环境文档里。

## Status

当前工程主线改为 `onset 优化`。核心路径不是继续堆单点规则，而是用“模型预标注 + 人工修订 + 回流训练”的闭环，持续产出新的 TELEFUNKEN bass DI track onset 训练数据。

当前主线闭环：

1. 从 TELEFUNKEN bass DI pool 中选择尚未充分标注的新 track / 新片段，保留音频来源和元数据。
2. 用当前 onset 模型生成候选 onset annotation。预标注阶段只允许生成一个可导入 Sonic Visualiser 的 CSV。
3. 在 Sonic Visualiser 中人工修订：保留真实 onset，删除误报，按 `c/w/s/i/u` 标注事件类型。
4. 从修订后的 `.sv` session 导出训练 manifest。
5. 将新 track 以较小但明确的权重加入训练，避免单首 track overfit。
6. 训练新的 base predictor / suppressor / selector candidate。
7. 全量跑 IDMT normal、IDMT all、recog1、recog2 aligned、recog3 aligned，并做 FP/FN 分桶。
8. 只有在 recall 不被明显伤害、FP bucket 有明确改善时，才考虑进入主线候选。

全链路无谱实时/准实时 bass transcription 仍是最终产品目标，但当前阶段的主要工程杠杆是 TELEFUNKEN onset 数据闭环。下游流程作为验收链路保留：

1. onset/event candidate detection
2. optional suppressor / local event cleanup
3. next-onset-bounded pitch windows
4. pitch candidate rerank / residual fallback
5. final verified MIDI output

当前没有真正切成多个 Git 分支；分支主要体现在模型、脚本参数和 `results/` 目录。

## Primary Entry Point

主流程 benchmark 入口：

```powershell
.\.conda\bass-pitch-ml\python.exe .\scripts\benchmark_blind_continuous_staged.py <manifest> --dataset-root <root> --event-detector ml_suppressor --onset-model <model> --onset-feature-model <feature_model> --onset-suppressor-model <suppressor> --ml-proposal-threshold 0.70 --ml-proposal-min-separation-s 0.06 --ml-suppressor-threshold 0.05 --target-sr 22050 --out-dir <out>
```

注意：`benchmark_blind_continuous_staged.py` 自身的 argparse 默认 `event_detector=energy`，这不是当前项目实际主线。主线必须显式传 `--event-detector ml_suppressor`。

## Active Onset Baselines

当前存在两个需要保护的 onset baseline：

| role | model/config | status |
|---|---|---|
| conservative current default candidate | `models/blind_onset_detector_v1.joblib` + `models/onset_suppressor_telefunken001_w025_v1.joblib` | 文档中多次写作默认/主候选，必须保留。 |
| noise-aware high-precision comparison | `models/blind_onset_detector_v1.joblib` + `models/onset_suppressor_telefunken001_004_noisei_v1.joblib` | 2026-06-09 新 base eval 的主要对照分支，必须保留。 |

通用参数：

- target sample rate: `22050`
- proposal threshold: `0.70`
- proposal minimum separation: `60ms`
- suppressor keep threshold: `0.05`
- feature onset model for older suppressor configs: `models/onset_ml_model_benchmark_real_aug_no_recog2_v1/random_forest.joblib`

## Active Onset Data Loop

人工标注主线使用 Sonic Visualiser，不魔改 SV。预测层作为初始候选，人工只做：

- 保留真实 onset。
- 删除明确误报。
- 将点标签改为 `c/w/s/i/u`。

模型预标注 CSV 规范：

- 在音频人工标注工作区内，只生成一个 CSV 文件。
- CSV 使用 Sonic Visualiser time/value 导入格式：无表头，每行 `time_s,c`。
- 所有模型预测 onset 默认 tag 都是 `c`；不要把 score、bucket、model name 等信息写进 label。
- 不要在音频人工标注工作区生成 benchmark 目录、诊断 CSV、summary、case slice、model metadata 或其它中间文件。
- 如果确实需要诊断文件，必须放在 `reports/`、`results/` 或其它非 `data/annotation_review` 目录。

推荐预标注入口：

```powershell
.\.conda\bass-pitch-ml\python.exe .\scripts\export_clean_onset_annotation_csv.py <audio.wav> --out-csv <annotation_folder>\model_onsets_c.csv
```

标签语义：

| label | meaning | training use |
|---|---|---|
| `c` | clear onset | strong positive |
| `w` | weak onset / hammer-on / pull-off-like weak event | weak positive |
| `s` | headless slide start | weak positive, point event |
| `i` | noise event, audible but not musical onset | typed hard negative for suppressor/selector |
| `u` | uncertain / ignore | excluded from positive and hard negative |

当前已有人工作业基础：

- TELEFUNKEN 001
- TELEFUNKEN 003
- TELEFUNKEN 004
- TELEFUNKEN 005
- IDMT 005 review

下一批数据应从 TELEFUNKEN bass DI 中选择尚未充分标注的新 track / 新片段，避免继续围绕已分析片段调参。真实线入保留为辅助验证，不作为当前标注主线。每个新 TELEFUNKEN track 都要记录：

- source path
- TELEFUNKEN track id / folder id
- annotated time range
- known caveats, for example slide-heavy, five-string, weak attack, fret buzz
- annotation weight used in training

## Active Pitch / Event Settings

当前 staged 代码默认或主线常用设置：

- `--max-window-policy microbatch_duration_guarded`
- `--final-selection-mode staged`
- `--pitch-candidate-rerank decay_aware_residual_fallback`
- `--octave-verify-down-mode strong_consensus`
- `--a2m-style-postprocess-filter` currently defaults to enabled in code via `parser.set_defaults(a2m_style_postprocess_filter=True)`.

备注：历史文档里曾出现过 A2M-style cleanup 默认开启又撤回的过程。以后报告必须在 summary JSON 里显式记录 `a2m_style_postprocess_filter`，不要只靠记忆判断。

## Recent Candidate Branches

| branch | artifact | decision |
|---|---|---|
| base c/w/s/i candidate predictor v1 | `models/base_onset_cwsi_candidate_v1_2026_06_09.joblib` | 不替换默认；保留为 diagnostic / selector feature source。 |
| paired newbase suppressor | `models/onset_suppressor_newbase_cwsi_candidate_v1_2026_06_09.joblib` | 不替换默认；保留用于复现 2026-06-09 报告。 |
| TELEFUNKEN 001+003 c/w/s/i suppressor | `models/onset_suppressor_telefunken001_003_cwsi_v1.joblib` | 不进主线；保留为人工标注流程验证和后续 class-aware selector 素材。 |
| TELEFUNKEN 001+003 w025/w010 suppressor | `models/onset_suppressor_telefunken001_003_w025_w010_v1.joblib` | 不进主线；可归档。 |
| native TELEFUNKEN suppressors | `models/onset_suppressor_telefunken001_w005_native_v1.joblib`, `models/onset_suppressor_telefunken001_w025_native_v1.joblib` | 不进 staged 22050 主线；可归档。 |

## Core Evaluation Sets

所有主线算法更新至少跑：

| dataset | manifest | dataset root |
|---|---|---|
| IDMT normal | `data/idmt_single_track_manifest_normal.csv` | `data/raw/IDMT-SMT-BASS-SINGLE-TRACKS` |
| IDMT all | `data/idmt_single_track_manifest_with_technique.csv` | `data/raw/IDMT-SMT-BASS-SINGLE-TRACKS` |
| recog test 1 | `data/recog_test_1_manifest_offset_m0p025_corrected.csv` | `.` |
| recog test 2 aligned | `data/recog_test_2_manifest_performance_aligned_smooth.csv` | `.` |
| recog test 3 aligned | `data/recog_test_3_manifest_eval_skip_first_performance_aligned_smooth.csv` | `.` |

每次 onset/event 更新后，必须额外跑：

```powershell
.\.conda\bass-pitch-ml\python.exe .\scripts\analyze_fp_buckets_local_ioi.py --out-dir <bucket_out> --only-dataset recog_test_1 --only-dataset recog_test_2 --only-dataset idmt_normal --only-dataset idmt_all --only-dataset recog_test_3 --result-dir recog_test_1=<run> --result-dir recog_test_2=<run> --result-dir idmt_normal=<run> --result-dir idmt_all=<run> --result-dir recog_test_3=<run>
```

## Protected Artifacts

Do not delete without deliberate replacement:

- `docs/TECHNICAL_ROUTE.md`
- `docs/CURRENT_MAINLINE.md`
- `docs/USER_REQUIREMENTS.md`
- `docs/ONSET_MANUAL_LABEL_SCHEMA_2026-06-09.md`
- `docs/PROJECT_ENVIRONMENT_AUDIT_2026-06-10.md`
- `docs/CLEANUP_PHASE1_PLAN_2026-06-10.md`
- `docs/DATA_DEDUP_PLAN_2026-06-10.md`
- `data/annotation_review/telefunken_bass_di_2026_06_08/*/*.sv`
- `data/annotation_review/telefunken_bass_di_2026_06_08/*/revised_training*/`
- `data/idmt_single_track_manifest_normal.csv`
- `data/idmt_single_track_manifest_with_technique.csv`
- aligned `recog_test_2` / `recog_test_3` manifests
- active/candidate models listed above
- latest full-suite result dirs from 2026-06-09 new-base evaluation until they are archived with registry entries

## Cleanup Rule

Before moving or deleting artifacts, update or regenerate:

- `reports/project_environment_registry_2026_06_10/data_artifact_index.csv`
- `reports/project_environment_registry_2026_06_10/model_registry.csv`
- `reports/project_environment_registry_2026_06_10/result_registry.csv`
- `reports/project_environment_registry_2026_06_10/summary.json`

Artifacts may be moved out of active workspace only when their registry status is `archive`, `reproducible`, or `discardable`, and they are not listed in Protected Artifacts.
