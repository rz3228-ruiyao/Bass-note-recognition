# 技术路线核心跟踪

本文件只保留当前主线判断和工程路线。历史专题报告已清理；需要复现旧实验时看 `results/` / `_artifact_archive/` 的 registry 和 manifest。

## 目标

项目最终目标是无谱实时/准实时 bass blind transcription。

当前工程主线是 `onset 优化`，通过 TELEFUNKEN bass DI track 的“模型预标注 + 人工修订 + 回流训练”建立数据飞轮。Pitch 和全链路 E2E 暂时作为验收链路保留，不再是当前阶段的主要优化入口。

主目标：

- `event/onset precision` 接近 `99%`：输出的 onset/event 尽量都是真实演奏事件。
- `event/onset recall` 接近 `99%`：真实演奏事件尽量不漏。
- `pitch accuracy` 接近 `99%`：已命中的事件最终 MIDI 尽量正确。
- `E2E` 接近 `99%`：以真实 note 为分母，要求 onset 命中且 MIDI 正确。

当前最重要的验收集：

- IDMT normal：主关注集，排除 technique 干扰后看正常音能力。
- IDMT all：辅助检查 slap、slide、dead/muted 等 technique 是否被伤。
- 真实线入 `recog_test_1/2/3`：辅助检查真实演奏漂移、噪声、打品、护弦、节奏误差。
- clean MODO aligned：用于可控诊断，不等价于真实泛化。

## 当前主流程

1. 生成 onset/event candidate。
2. 用 suppressor / local cleanup 压掉明显 FP。
3. 以 next onset / local duration 约束 pitch window。
4. 枚举多窗口 pitch candidate。
5. 用 pitch scorer / reranker / residual fallback 选 final MIDI。
6. 输出 final verified events。

当前可执行入口见 `docs/CURRENT_MAINLINE.md`。注意 `benchmark_blind_continuous_staged.py` 的 argparse 默认 `event_detector=energy` 不是项目主线；主线要显式使用 `--event-detector ml_suppressor`。

## Onset/Event 路线

当前默认候选：

- `models/blind_onset_detector_v1.joblib`
- `models/onset_suppressor_telefunken001_w025_v1.joblib`
- 对照高精度分支：`models/onset_suppressor_telefunken001_004_noisei_v1.joblib`

当前判断：

- 最大问题不是完全随机噪声，而是真实 attack 附近、相邻音之间、滑音、止音、打品、残响扰动里的假事件。
- 仅靠全局阈值很难同时得到 99% precision 和 99% recall。
- 人工标注 TELEFUNKEN 001/003/004/005 后，`c/w/s/i` 标签有价值，但直接训练新的 base predictor 还不能替换主线。
- `i=noise event` 应作为有声但非 musical onset 的 hard negative；它不是“没有声音”。

当前主线闭环：

1. 从 TELEFUNKEN bass DI pool 中选择尚未充分标注的新 track / 新片段。
2. 当前模型先跑出 onset 候选 annotation。
3. 人工在 Sonic Visualiser 中修订：真实 onset 保留，误报删除，必要时标 `c/w/s/i/u`。
4. 从 `.sv` session 导出训练 manifest。
5. 将新 track 以受控权重加入训练，避免 overfit 某一首或某一种演奏。
6. 训练新 base predictor / suppressor / selector candidate。
7. 用全量评估集和 FP/FN 分桶判断是否真的提升。

短期方向：

- 继续使用当前 `ml_suppressor` 作为 baseline 和预标注模型。
- 优先扩充 TELEFUNKEN bass DI 人工修订数据，而不是继续只调规则。
- 以人工标注数据训练 class-aware selector / suppressor，而不是只做 keep/drop。
- 每次 onset 更新必须全量跑 IDMT normal、IDMT all、recog1、recog2 aligned、recog3 aligned，并做 FP/FN 分桶。

暂不进入默认主线的方向：

- mel attack scorer：能找到 attack-like candidate，但 FP 过多。
- attack region true-mask v1：clean MODO 好，真实泛化不足。
- microbatch count-first 旧实验：方向重要，但旧版本没有带来根本提升。
- pairwise/local IOI selector：有分析价值，但受 pitch 正确性和标注口径影响，暂不单独替换主线。

## Pitch 路线

当前主线思想：

- 不再把 fast YIN + validation 当成唯一思路。
- microbatch 场景下可以知道局部 note duration，因此 pitch window 应该按局部时长动态选择。
- 短音使用短音友好的窗口，长音使用更稳定的后移窗口。
- 如果短音离下个音很远，不能只看 next onset；要同时看 sustain/decay 和 candidate confidence。

当前主线组件：

- `--max-window-policy microbatch_duration_guarded`
- `--final-selection-mode staged`
- `--pitch-candidate-rerank decay_aware_residual_fallback`
- `--octave-verify-down-mode strong_consensus`
- `models/pitch_candidate_scorer_mainline_decay_aware_v1.joblib`
- `models/pitch_candidate_ranker_local_ioi_v2.joblib`

当前判断：

- pitch 侧主要要避免上一音 sustain/release、换弦、换把位、护弦噪音和泛音干扰。
- selector 训练和 pitch 正确性强绑定；pitch 不够稳时，selector 很难判断哪个窗口更好。
- 暂时目标可以降为：先保证每个真实 event 附近存在至少一个 high-confidence 正确 pitch window，再训练 selector。

## Technique 路线

当前主目标仍是 normal note 的 99% 可用性。

Technique 的工程作用：

- IDMT all 用于检查 slap、dead/muted、slide 等是否被主线误伤。
- 人工标注中 `w` 表示 weak onset，`s` 表示无头滑音开始点，`i` 表示 noise event。
- `slap` 和 `muted/dead` 本身算 onset，不应被额外排除。
- slide 当前以点事件处理，`s` 是无头滑音开始位置，不做区域标签。

暂不把 technique classifier 作为主线复杂分支的前置依赖。原因是 normal onset/pitch 还没有稳定到 99%，过早分支会放大标注和训练误差。

## 标注路线

当前使用 Sonic Visualiser，不魔改 SV。

人工标注点标签：

- `c`: clear onset。
- `w`: weak onset。
- `s`: slide onset，无头滑音开始点。
- `i`: noise event，有声但非 musical onset。
- `u`: uncertain / ignore。

误报候选直接删除，不标 `d`。

详细协议见 `docs/ONSET_MANUAL_LABEL_SCHEMA_2026-06-09.md`。

## 报告和评估硬规则

每份报告必须写清指标定义，至少包括：

- `gold`
- `pred`
- `TP`
- `FP`
- `FN`
- `precision`
- `recall`
- `FP/min`
- `matched pitch`
- `E2E`
- 分桶口径和 matching tolerance

算法更新后不能只跑单个录音。默认要全量跑：

- IDMT normal
- IDMT all
- recog test 1
- recog test 2 aligned
- recog test 3 aligned

新增算法还要补：

- FP/FN bucket delta。
- 典型错误切片，必要时慢放、click / no-click 两版。
- 明确前后对比和是否 overfit 某段 track。

## 下一步优先级

1. 选择新的 TELEFUNKEN bass DI track / 片段，用当前模型生成 onset annotation，交给人工修订。
2. 将人工修订后的新 track 导出为训练 manifest，以受控权重加入训练，保护 recall、避免单曲 overfit。
3. 在新旧标注混合数据上训练 base predictor / suppressor / class-aware local selector，并和当前 `ml_suppressor` baseline 对比。
4. 全量跑 IDMT normal、IDMT all、recog1、recog2 aligned、recog3 aligned，报告 FP/FN 分桶和前后对比。
5. pitch 侧只维护 high-confidence window oracle 和 E2E 验收链路，暂不作为当前主要优化入口。
6. 数据和结果继续保持 registry / manifest 管理，避免实验残留再次淹没主线。
