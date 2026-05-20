# Bass Pitch Recognition Benchmark

这个小项目用于测试“从贝斯音频提取具体 MIDI 音高”的准确率和速度。

核心流程：

1. 用公开贝斯数据集生成 `manifest.csv`。
2. 对每个音频片段运行多种 F0 / pitch detection 算法。
3. 将预测频率量化到最近 MIDI 音高；`exact_midi_accuracy` 是主指标，要求音名和八度都正确。
4. 同时输出 pitch-class accuracy 和 cents 误差指标，用来区分八度/谐波错误与真实音准偏差。

## 数据集

首选真实贝斯数据：

- [IDMT-SMT-Bass](https://www.idmt.fraunhofer.de/en/publications/datasets/bass.html) / [Zenodo](https://zenodo.org/records/7188892)：约 4300 个单音 WAV，44.1 kHz/24-bit，覆盖四弦贝斯 E1(41.2 Hz) 到 G3(196 Hz)，适合单音 pitch-class 测试。许可为 CC BY-NC-ND 4.0。
- [IDMT-SMT-Bass-Single-Track](https://www.idmt.fraunhofer.de/en/publications/datasets/bass_lines.html) / [Zenodo](https://zenodo.org/records/7544099)：17 条贝斯线，约 20.5 MB，每个音符有 onset、offset、pitch 标注，适合先跑小规模真实音频评估。
- [FiloBass](https://huggingface.co/datasets/xavriley/FiloBass)：真实爵士贝斯/低音提琴声部，包含 isolated bass stems、fully aligned MIDI 和 MusicXML。当前脚本默认使用 `midi_fully_aligned`，避开合成贝斯音色。

可选合成贝斯线：

- [NeuralAcid Basslines](https://huggingface.co/datasets/intrect/neuralacid-basslines)：CC-BY-4.0，单声部合成贝斯线，带 token / piano-roll / audio 对齐数据。它更像音频到 MIDI/贝斯线转录基准，不是真实演奏音色。

## 算法

已实现的核心算法：

- `fft_peak`：窗口化 FFT 在贝斯范围内找最大峰，速度快，作为 baseline。
- `hps`：Harmonic Product Spectrum，适合基频较弱但谐波明显的低音。
- `bass_adf`：面向电贝司的 Absolute Difference Function / AMDF 周期搜索，偏低延迟思路。
- `swipe_prime`：SWIPE′ 风格的 prime-harmonic 谱模板匹配，尝试降低弱基频和子谐波错误。
- `twm`：Two-Way Mismatch，比较实际谱峰与候选 F0 的谐波模板。
- `autocorrelation`：时域归一化自相关，根据周期搜索 F0。
- `yin`：YIN 风格 cumulative mean normalized difference，适合单声部音乐/语音 F0。

可选算法接口：

- `librosa_yin` / `librosa_pyin`：librosa 的 YIN 与 pYIN 实现。librosa 文档说明 YIN 是自相关类 F0 估计方法，pYIN 是 probabilistic YIN。
- `aubio_yinfft`：aubio 的 spectral YIN，aubio 文档列出 `yinfft`, `yin`, `yinfast`, `fcomb`, `mcomb`, `schmitt`, `specacf` 等 pitch methods。
- `crepe_tiny`：CREPE tiny 神经网络模型。CREPE 论文提出直接从 waveform 估计单声部 F0，并提供开源 Python 模块。

参考：

- YIN: Alain de Cheveigné and Hideki Kawahara, “YIN, a fundamental frequency estimator for speech and music”, JASA 2002.
- pYIN: Mauch and Dixon, “pYIN: A fundamental frequency estimator”, ICASSP 2014.
- CREPE: Kim et al., “CREPE: A Convolutional Representation for Pitch Estimation”, ICASSP 2018.
- aubio pitch docs: https://aubio.org/manual/latest/py_analysis.html
- librosa YIN docs: https://librosa.org/doc/latest/generated/librosa.yin.html

## 安装

```powershell
python -m pip install -e .
```

可选算法按需安装：

```powershell
python -m pip install -e ".[librosa]"
python -m pip install -e ".[aubio]"
python -m pip install -e ".[crepe]"
```

## 下载数据

```powershell
python scripts/download_dataset.py idmt-bass-single-track --out-dir data/raw
python scripts/download_dataset.py idmt-bass-isolated --out-dir data/raw
```

如果 Zenodo 对脚本下载返回 403，请在浏览器打开对应 Zenodo 页面手动下载 zip，放到 `data/raw/`，再解压。

## 生成 Manifest

如果 WAV 文件名里含 `E1`, `F#2`, `midi40`, `string1_fret5` 等信息：

```powershell
python scripts/make_manifest.py data/raw/IDMT-SMT-BASS --mode filename --output data/idmt_bass_manifest.csv
```

如果数据集包含同名 MusicXML 与 WAV：

```powershell
python scripts/make_manifest.py data/raw/IDMT-SMT-BASS-SINGLE-TRACKS --mode musicxml --output data/idmt_single_track_manifest.csv
```

也可以手写 CSV，至少包含：

```csv
audio_path,midi,start_s,end_s
track01.wav,40,0.120,0.430
```

支持的目标列：`midi`、`note`、`frequency_hz`、`pitch_class` 任意一个。

## 跑基准

```powershell
python scripts/benchmark_pitch.py data/idmt_bass_manifest.csv --dataset-root data/raw/IDMT-SMT-BASS --out-dir results
```

快速抽样：

```powershell
python scripts/benchmark_pitch.py data/idmt_bass_manifest.csv --dataset-root data/raw/IDMT-SMT-BASS --limit 100 --out-dir results/quick
```

FiloBass 真实录音示例：

```powershell
python scripts/prepare_filobass_subset.py --out-dir data/filobass --tracks 5 --midi-dir midi_fully_aligned --min-duration-s 0.18 --max-events-per-track 100 --max-events 500 --manifest data/filobass_manifest_5tracks_500events.csv
python scripts/benchmark_pitch.py data/filobass_manifest_5tracks_500events.csv --dataset-root data/filobass --out-dir results/filobass_5tracks_500events --fmin 35 --fmax 400 --target-sr 22050 --trim-edges-ms 0
```

包含可选算法：

```powershell
python scripts/benchmark_pitch.py data/idmt_bass_manifest.csv --algorithms fft_peak,hps,autocorrelation,yin,librosa_yin,librosa_pyin,aubio_yinfft,crepe_tiny
```

输出：

- `results/pitch_benchmark_detail.csv`
- `results/pitch_benchmark_summary.csv`
- `results/pitch_benchmark_summary.json`

关键指标：

- `exact_midi_accuracy`：主指标，要求预测频率四舍五入到的 MIDI 编号完全等于标注。
- `within_25_cents_accuracy` / `within_50_cents_accuracy`：预测频率距离标注 MIDI 音高是否在 ±25/±50 cents 内。无 F0 预测按错误计。
- `median_abs_cents_error`：有 F0 预测样本的中位绝对 cents 误差。
- `pitch_class_accuracy`：只看 12-TET 音名，不看八度，主要用于诊断八度错误。

## 测试

仓库自带合成低音贝斯音色测例，每个核心算法都会测试 pitch-class accuracy 和速度烟测：

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests
```
