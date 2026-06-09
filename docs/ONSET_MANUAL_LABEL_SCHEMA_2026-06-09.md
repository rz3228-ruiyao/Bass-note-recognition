# Onset 人工标注协议 2026-06-09

## 当前决策

不改 Sonic Visualiser 本体。人工复核继续使用官方 Sonic Visualiser 的 Time Instants layer。

当前模型预测的是点事件，不预测区域。因此所有有效 onset 都标成点：

- `c`: clear onset，清晰拨弦或清晰发音的主线正例。
- `w`: weak onset，弱 attack、左手击勾弦等弱但有音乐意图的发音。
- `s`: slide onset，无头滑音开始点；结束位置由音符结束或下一事件推断，不单独标区域。
- `i`: noise event，确实有声学事件，但不是 musical onset，例如手噪、弦噪、release/transition 噪声；导出为 typed hard negative。
- `u`: uncertain / ignore，不确定或暂不训练的点；保护附近候选不导出 hard negative。

误报候选不打 `d`，直接从 layer 里删除。

## 模型预标注 CSV 规范

给 Sonic Visualiser 的模型预标注只生成一个 CSV 文件。

CSV 格式：

```csv
time_s,c
```

实际文件不写表头，每一行只有两列：

- 第 1 列：onset 时间，单位秒。
- 第 2 列：默认标签，必须是 `c`。

硬规则：

- 所有模型预测 onset 默认给 `c` tag。
- 不要把 score、bucket、模型名、是否 TP/FP 等诊断信息写进 label。
- 不要在音频人工标注工作区生成 benchmark 目录、case review 目录、summary、diagnostic CSV、click/no-click 切片或其它中间文件。
- 如果诊断文件确实有必要，放到 `reports/`、`results/` 或其它非 `data/annotation_review` 目录。
- 当前推荐脚本是 `scripts/export_clean_onset_annotation_csv.py`；它默认只写一个 CSV。

推荐命令：

```powershell
.\.conda\bass-pitch-ml\python.exe .\scripts\export_clean_onset_annotation_csv.py `
  <annotation_folder>\audio.wav `
  --out-csv <annotation_folder>\model_onsets_c.csv
```

## Session 结构

人工复核 session 只保留一个主要候选 layer：

| layer | 用途 |
|---|---|
| `TP` / `tp` | 所有保留 onset 点，包括原本的 TP 和人工补出的 FN |

原来的 `FN` layer 已合并进 `TP/tp` layer。下一轮人工复核时，不需要再跨 layer 移动点；只需要在同一个 layer 里把默认 `c` 改成 `w`、`s`、`i` 或 `u`，误报点直接删除。

已处理的 session：

- `data/annotation_review/telefunken_bass_di_2026_06_08/001_ALCHEMY_BASS_Bass_DI_TDA_1_02/session_human_revised.sv`: `tp` layer，`591` 点，其中 `c=487`、`w=94`、`s=10`、`i=0`。
- `data/annotation_review/telefunken_bass_di_2026_06_08/003_Alchemy_Microphone_Series_AUDIO_FILES_BEDROCK_LA_BASS_DI_TDP_1/session.sv`: `TP` layer，`787` 点，其中 `c=642`、`w=127`、`s=18`、`i=0`。
- `data/annotation_review/telefunken_bass_di_2026_06_08/004_andrew_cole_audio_BASS_DI_1081/session_model_001_w025_keep005.sv`: `model_001_w025_c` layer，`290` 点，其中 `c=224`、`w=23`、`s=11`、`i=32`。这里 `i` 是 noise event hard negative。

这两个 session 已导出 `revised_training_cwsi_2026_06_09` 训练包。001 使用 `annotation_weight=0.25`，003 使用 `annotation_weight=0.10`；删除掉且远离 positive / noise / ignore 点的旧候选会作为低权重 hard negative。

## 推荐操作

1. 打开 session。
2. 选中唯一的 `TP/tp` Time Instants layer。
3. 默认所有点都是 `c`。
4. 只把少数特殊点手动改成：
   - `w`: 弱 attack / 弱发音。
   - `s`: 无头滑音开始点。
   - `i`: 有声噪声事件，不是 musical onset。
   - `u`: 不确定、暂不训练。
5. 确认误报点直接删除。
6. 保存 session。

## Manifest 命令

单层 `c/w/s/i` 复核建议使用：

```powershell
.\.conda\bass-pitch-ml\python.exe .\scripts\build_revised_onset_training_manifests.py `
  <session.sv> `
  --detections-csv <detected_onsets_full.csv> `
  --out-dir <revised_training_dir> `
  --positive-layer-map TP=clear_onset:strong:1.0 `
  --point-label-map w=weak_onset:weak:0.5 `
  --point-label-map s=slide_onset:weak:0.35 `
  --negative-point-label-map i=noise_event:hard:1.0 `
  --ignore-point-label u `
  --match-tolerance-ms 3.0 `
  --annotation-weight 0.25
```

说明：

- `c` 不需要显式 map；它继承 `TP/tp` layer 的 `clear_onset` 类型。
- `w` 和 `s` 通过 `--point-label-map` 覆盖成弱正例。
- `i` 通过 `--negative-point-label-map` 导出为 typed hard negative，不作为 musical positive。
- `u` 通过 `--ignore-point-label` 保护附近候选，不作为正例，也不作为 hard negative。
- 删除掉的候选如果远离保留点，会作为弱 hard negative 导出。

## 指标口径

后续报告必须拆开：

- `clear precision`: 预测 onset 中命中 `clear_onset` 的比例。
- `clear recall`: `clear_onset` 中被预测命中的比例。
- `weak recall`: `weak_onset` 中被预测命中的比例。
- `slide recall`: `slide_onset` 中被预测命中的比例；`slide_onset` 是无头滑音开始点。
- `any-event precision`: 预测 onset 命中 clear/weak/slide 任一有效点事件的比例。
- `noise-event hard negative`: 人工标成 `i` 的有声噪声事件，是明确负例。
- `deleted-candidate hard negative`: 人工明确删除、且不靠近 clear/weak/slide/noise/ignore 的候选。

工程判断：normal 99% 主目标仍以 `clear_onset` 为主；`weak_onset` 和 `slide_onset` 是细节能力，不应被当前主指标吞掉，也不应被当成噪声训练掉。
