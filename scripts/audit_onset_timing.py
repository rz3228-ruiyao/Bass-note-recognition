from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bass_pitch.audio import frame_audio, read_audio, rms_energy
from bass_pitch.benchmark import write_csv
from benchmark_onsets import moving_average


def parse_float(value: object) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None
    return float(text)


def track_from_path(path: str | Path) -> str:
    return Path(str(path)).stem


def resolve_audio_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return ROOT / path


def read_detail(path: Path, *, split: str, refine_method: str) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return [
        row
        for row in rows
        if (split == "all" or row.get("split") == split)
        and (not refine_method or row.get("onset_refine_method") == refine_method)
    ]


def envelope_around(
    y: np.ndarray,
    sr: int,
    *,
    center_s: float,
    before_s: float,
    after_s: float,
    frame_length: int,
    hop_length: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    start_s = max(0.0, center_s - before_s)
    end_s = min(len(y) / float(sr), center_s + after_s)
    start = int(round(start_s * sr))
    end = int(round(end_s * sr))
    clip = np.asarray(y[start:end], dtype=np.float32)
    frames = frame_audio(clip, frame_length=frame_length, hop_length=hop_length)
    energy = np.asarray(rms_energy(frames), dtype=np.float64)
    energy = moving_average(energy, max(1, int(round(0.006 * sr / hop_length))))
    times = start_s + np.arange(len(energy), dtype=np.float64) * float(hop_length) / float(sr)
    return times, energy, start_s


def local_energy_marks(
    times: np.ndarray,
    energy: np.ndarray,
    *,
    target_s: float,
    before_s: float,
    after_s: float,
    ratios: tuple[float, ...],
) -> dict[str, object]:
    marks: dict[str, object] = {}
    if len(times) == 0 or len(energy) == 0:
        for ratio in ratios:
            marks[f"energy_cross_{int(round(ratio * 100))}_s"] = ""
            marks[f"energy_cross_{int(round(ratio * 100))}_err_ms"] = ""
        marks["max_slope_s"] = ""
        marks["max_slope_err_ms"] = ""
        marks["local_peak_s"] = ""
        marks["local_peak_err_ms"] = ""
        return marks

    mask = (times >= target_s - before_s) & (times <= target_s + after_s)
    indices = np.flatnonzero(mask)
    if len(indices) < 2:
        return local_energy_marks(np.zeros(0), np.zeros(0), target_s=target_s, before_s=before_s, after_s=after_s, ratios=ratios)

    local_energy = energy[indices]
    baseline = float(np.percentile(local_energy, 10.0))
    peak_pos = int(np.argmax(local_energy))
    peak_index = int(indices[peak_pos])
    peak_time = float(times[peak_index])
    peak_value = float(local_energy[peak_pos])

    for ratio in ratios:
        key = int(round(ratio * 100))
        if peak_value <= baseline + 1e-12:
            marks[f"energy_cross_{key}_s"] = ""
            marks[f"energy_cross_{key}_err_ms"] = ""
            continue
        threshold = baseline + ratio * (peak_value - baseline)
        above = local_energy >= threshold
        if not np.any(above):
            marks[f"energy_cross_{key}_s"] = ""
            marks[f"energy_cross_{key}_err_ms"] = ""
            continue
        first = int(np.argmax(above))
        cross_index = int(indices[first])
        cross_time = float(times[cross_index])
        if first > 0:
            prev_index = int(indices[first - 1])
            prev_value = float(energy[prev_index])
            curr_value = float(energy[cross_index])
            if curr_value > prev_value + 1e-12:
                alpha = (threshold - prev_value) / (curr_value - prev_value)
                cross_time = float(times[prev_index] + alpha * (times[cross_index] - times[prev_index]))
        marks[f"energy_cross_{key}_s"] = cross_time
        marks[f"energy_cross_{key}_err_ms"] = 1000.0 * (cross_time - target_s)

    slopes = np.diff(local_energy)
    if len(slopes) and float(np.max(slopes)) > 1e-12:
        slope_index = int(indices[int(np.argmax(slopes)) + 1])
        slope_time = float(times[slope_index])
        marks["max_slope_s"] = slope_time
        marks["max_slope_err_ms"] = 1000.0 * (slope_time - target_s)
    else:
        marks["max_slope_s"] = ""
        marks["max_slope_err_ms"] = ""

    marks["local_peak_s"] = peak_time
    marks["local_peak_err_ms"] = 1000.0 * (peak_time - target_s)
    marks["energy_baseline"] = baseline
    marks["energy_peak"] = peak_value
    return marks


def classify_error(error_s: float | None, *, tolerance_s: float) -> str:
    if error_s is None:
        return "miss"
    if abs(error_s) <= tolerance_s:
        return "hit"
    return "late" if error_s > 0 else "early"


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def summarize(rows: list[dict[str, object]], group_key: str) -> list[dict[str, object]]:
    groups: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault(str(row.get(group_key, "")), []).append(row)
    out: list[dict[str, object]] = []
    for key, group in sorted(groups.items()):
        errors = [float(row["timing_error_ms"]) for row in group if row["timing_error_ms"] != ""]
        total = len(group)
        hit = sum(1 for row in group if row["error_class"] == "hit")
        early = sum(1 for row in group if row["error_class"] == "early")
        late = sum(1 for row in group if row["error_class"] == "late")
        miss = sum(1 for row in group if row["error_class"] == "miss")
        out.append(
            {
                group_key: key,
                "items": total,
                "hit_rate": hit / total if total else 0.0,
                "hit": hit,
                "early": early,
                "late": late,
                "miss": miss,
                "median_error_ms": percentile(errors, 50.0),
                "median_abs_error_ms": percentile([abs(value) for value in errors], 50.0),
                "p90_abs_error_ms": percentile([abs(value) for value in errors], 90.0),
            }
        )
    return out


def plot_outlier(
    row: dict[str, object],
    *,
    y: np.ndarray,
    sr: int,
    out_path: Path,
    before_s: float,
    after_s: float,
    frame_length: int,
    hop_length: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target_s = float(row["target_start_s"])
    start_s = max(0.0, target_s - before_s)
    end_s = min(len(y) / float(sr), target_s + after_s)
    start = int(round(start_s * sr))
    end = int(round(end_s * sr))
    clip = np.asarray(y[start:end], dtype=np.float32)
    wave_times = start_s + np.arange(len(clip), dtype=np.float64) / float(sr)
    env_times, env, _ = envelope_around(
        y,
        sr,
        center_s=target_s,
        before_s=before_s,
        after_s=after_s,
        frame_length=frame_length,
        hop_length=hop_length,
    )
    env_norm = env / max(float(np.max(env)), 1e-12)
    wave_norm = clip / max(float(np.max(np.abs(clip))), 1e-12) if len(clip) else clip

    fig, ax = plt.subplots(figsize=(9, 3.2), constrained_layout=True)
    ax.plot(wave_times, wave_norm, color="#777777", linewidth=0.7, label="waveform")
    ax.plot(env_times, env_norm, color="#1f77b4", linewidth=1.8, label="RMS envelope")
    ax.axvline(target_s, color="#2ca02c", linewidth=2.0, label="annotation")
    selected_s = row.get("selected_time_s")
    if selected_s != "":
        ax.axvline(float(selected_s), color="#d62728", linewidth=2.0, label="selected")
    for key, color in (("energy_cross_20_s", "#ff7f0e"), ("max_slope_s", "#9467bd")):
        value = row.get(key)
        if value != "":
            ax.axvline(float(value), color=color, linewidth=1.4, linestyle="--", label=key.replace("_s", ""))
    ax.set_title(
        f"{row['track']} {row['target_note']} {row['error_class']} "
        f"err={row['timing_error_ms']}ms"
    )
    ax.set_xlim(start_s, end_s)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("time (s)")
    ax.legend(loc="upper right", fontsize=8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit score-window onset timing errors.")
    parser.add_argument("detail_csv", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--split", default="test", choices=["train", "test", "all"])
    parser.add_argument("--refine-method", default="none")
    parser.add_argument("--target-sr", type=int, default=22050)
    parser.add_argument("--tolerance-s", type=float, default=0.05)
    parser.add_argument("--context-before-s", type=float, default=0.16)
    parser.add_argument("--context-after-s", type=float, default=0.18)
    parser.add_argument("--energy-frame-length", type=int, default=256)
    parser.add_argument("--energy-hop-length", type=int, default=32)
    parser.add_argument("--max-plots", type=int, default=40)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = read_detail(args.detail_csv, split=args.split, refine_method=args.refine_method)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    audio_cache: dict[Path, tuple[int, np.ndarray]] = {}
    audit_rows: list[dict[str, object]] = []
    for row in rows:
        audio_path = resolve_audio_path(row["audio_path"])
        if audio_path not in audio_cache:
            audio_cache[audio_path] = read_audio(audio_path, target_sr=args.target_sr)
        sr, y = audio_cache[audio_path]
        target_s = float(row["target_start_s"])
        selected_s = parse_float(row.get("selected_time_s"))
        timing_error_s = None if selected_s is None else selected_s - target_s
        env_times, env, _ = envelope_around(
            y,
            sr,
            center_s=target_s,
            before_s=args.context_before_s,
            after_s=args.context_after_s,
            frame_length=args.energy_frame_length,
            hop_length=args.energy_hop_length,
        )
        marks = local_energy_marks(
            env_times,
            env,
            target_s=target_s,
            before_s=args.context_before_s,
            after_s=args.context_after_s,
            ratios=(0.2, 0.5, 0.8),
        )
        audit_rows.append(
            {
                "item_index": row["item_index"],
                "split": row.get("split", ""),
                "track": track_from_path(row["audio_path"]),
                "expression_style": row.get("expression_style", ""),
                "target_note": row.get("target_note", ""),
                "target_midi": row.get("target_midi", ""),
                "target_start_s": target_s,
                "target_end_s": row.get("target_end_s", ""),
                "selected_time_s": "" if selected_s is None else selected_s,
                "selected_score": row.get("selected_score", ""),
                "timing_error_ms": "" if timing_error_s is None else 1000.0 * timing_error_s,
                "abs_timing_error_ms": "" if timing_error_s is None else 1000.0 * abs(timing_error_s),
                "error_class": classify_error(timing_error_s, tolerance_s=args.tolerance_s),
                "audio_path": row["audio_path"],
                **marks,
            }
        )

    write_csv(args.out_dir / "onset_timing_audit.csv", audit_rows)
    track_summary = summarize(audit_rows, "track")
    expression_summary = summarize(audit_rows, "expression_style")
    write_csv(args.out_dir / "onset_timing_by_track.csv", track_summary)
    write_csv(args.out_dir / "onset_timing_by_expression.csv", expression_summary)
    with (args.out_dir / "onset_timing_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "detail_csv": str(args.detail_csv),
                "split": args.split,
                "refine_method": args.refine_method,
                "items": len(audit_rows),
                "track_summary": track_summary,
                "expression_summary": expression_summary,
            },
            fh,
            indent=2,
        )

    outliers = [
        row
        for row in audit_rows
        if row["error_class"] != "hit" and row["selected_time_s"] != ""
    ]
    outliers.sort(key=lambda row: float(row["abs_timing_error_ms"]), reverse=True)
    for index, row in enumerate(outliers[: args.max_plots], start=1):
        audio_path = resolve_audio_path(str(row["audio_path"]))
        sr, y = audio_cache[audio_path]
        plot_path = args.out_dir / "plots" / f"{index:03d}_{row['track']}_{row['item_index']}_{row['error_class']}.png"
        plot_outlier(
            row,
            y=y,
            sr=sr,
            out_path=plot_path,
            before_s=args.context_before_s,
            after_s=args.context_after_s,
            frame_length=args.energy_frame_length,
            hop_length=args.energy_hop_length,
        )

    print(f"items={len(audit_rows)} outliers={len(outliers)} plots={min(len(outliers), args.max_plots)}")
    for row in sorted(track_summary, key=lambda item: (float(item["hit_rate"]), -int(item["items"])))[:10]:
        print(
            f"track={row['track']} items={row['items']} hit={100.0 * float(row['hit_rate']):.2f}% "
            f"early={row['early']} late={row['late']} miss={row['miss']} "
            f"p90_abs_ms={row['p90_abs_error_ms']}"
        )
    print(f"Wrote onset timing audit to {args.out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
