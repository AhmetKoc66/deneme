from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import torch
from silero_vad import get_speech_timestamps, load_silero_vad


REGIONS = {
    "akdeniz": ("akdeniz", "akdeniz"),
    "dogu": ("dogu_anadolu", "dogu_anadolu"),
    "ege": ("ege", "ege"),
    "ic_anadolu": ("ic_anadolu", "ic_anadolu"),
    "karadeniz": ("karadeniz", "karadeniz"),
    "trakya": ("trakya", "trakya"),
}


def normalize_peak(audio: np.ndarray, target: float = 0.95) -> np.ndarray:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak <= 1e-9:
        return audio.astype(np.float32)
    return (audio / peak * target).astype(np.float32)


def rms_trim_edges(audio: np.ndarray, sr: int, abs_floor: float, rel_floor: float) -> np.ndarray:
    """Tightly trim low-energy edges left after VAD without padding speech."""
    if audio.size < int(0.05 * sr):
        return audio
    frame = max(160, int(0.02 * sr))
    hop = max(80, int(0.005 * sr))
    rms = librosa.feature.rms(y=audio, frame_length=frame, hop_length=hop, center=False)[0]
    if rms.size == 0:
        return audio
    threshold = max(abs_floor, float(np.max(rms)) * rel_floor)
    active = np.flatnonzero(rms >= threshold)
    if active.size == 0:
        return np.array([], dtype=np.float32)
    start = max(0, int(active[0] * hop))
    end = min(audio.size, int(active[-1] * hop + frame))
    return audio[start:end].astype(np.float32)


def looks_like_breath_or_noise(audio: np.ndarray, sr: int) -> bool:
    """Conservative breath/noise filter for very short VAD fragments."""
    duration = audio.size / sr if sr else 0.0
    if duration >= 0.75 or audio.size < int(0.12 * sr):
        return False
    rms = float(np.sqrt(np.mean(audio**2)) + 1e-9)
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(audio)))
    flatness = float(np.mean(librosa.feature.spectral_flatness(y=audio)))
    return rms < 0.035 and zcr > 0.16 and flatness > 0.22


def extract_speech_only(
    audio: np.ndarray,
    sr: int,
    model: Any,
    args: argparse.Namespace,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    wav = torch.from_numpy(audio.astype(np.float32))
    timestamps = get_speech_timestamps(
        wav,
        model,
        sampling_rate=sr,
        threshold=args.vad_threshold,
        min_speech_duration_ms=args.min_speech_ms,
        min_silence_duration_ms=args.min_silence_ms,
        speech_pad_ms=0,
    )

    chunks: list[np.ndarray] = []
    kept_ranges: list[dict[str, Any]] = []
    for ts in timestamps:
        start = max(0, int(ts["start"]))
        end = min(audio.size, int(ts["end"]))
        chunk = audio[start:end].astype(np.float32)
        chunk = rms_trim_edges(chunk, sr, args.edge_abs_rms, args.edge_rel_rms)
        duration = chunk.size / sr
        if duration < args.min_chunk_sec:
            continue
        if float(np.mean(np.abs(chunk))) < args.min_abs_mean:
            continue
        if args.drop_breath_like and looks_like_breath_or_noise(chunk, sr):
            continue
        chunk = normalize_peak(chunk, target=0.90)
        chunks.append(chunk)
        kept_ranges.append(
            {
                "vad_start_sec": round(start / sr, 3),
                "vad_end_sec": round(end / sr, 3),
                "kept_duration_sec": round(duration, 3),
            }
        )

    if not chunks:
        return np.array([], dtype=np.float32), []
    return np.concatenate(chunks).astype(np.float32), kept_ranges


def write_windows(
    speech_only: np.ndarray,
    sr: int,
    source_id: str,
    label: str,
    raw_path: Path,
    out_audio: Path,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    win = int(args.window_sec * sr)
    stride = int(args.stride_sec * sr)
    if speech_only.size < win:
        return []

    rows: list[dict[str, Any]] = []
    local_idx = 0
    for start in range(0, speech_only.size - win + 1, stride):
        end = start + win
        clip = speech_only[start:end]
        if float(np.mean(np.abs(clip))) < args.min_abs_mean:
            continue
        out_name = f"{source_id}_p4s_{local_idx:05d}.wav"
        out_path = out_audio / out_name
        sf.write(out_path.as_posix(), clip, sr)
        rows.append(
            {
                "audio_path": out_path.as_posix(),
                "segment_path": out_path.as_posix(),
                "label": label,
                "source": "prod4s_overlap_vad",
                "source_type": "prod4s_overlap_vad",
                "source_id": source_id,
                "speaker_id": source_id,
                "city": "",
                "source_url": "",
                "quality_reason": "clean_vocal_final_strict_vad_4s_stride2s",
                "dialect_strength": "",
                "raw_path": raw_path.as_posix(),
                "is_clean": "1",
                "start_sec": f"{start / sr:.3f}",
                "end_sec": f"{end / sr:.3f}",
                "duration_sec": f"{args.window_sec:.3f}",
            }
        )
        local_idx += 1
    return rows


def safe_clear(path: Path, dataset_root: Path, output_name: str) -> None:
    resolved = path.resolve()
    root = dataset_root.resolve()
    if output_name not in resolved.parts or root not in resolved.parents:
        raise RuntimeError(f"Refusing to clear unexpected path: {resolved}")
    if path.exists():
        shutil.rmtree(path)


def build_region(
    folder: str,
    label: str,
    metadata_label: str,
    dataset_root: Path,
    model: Any,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    input_dir = dataset_root / folder / "data" / args.input_name
    out_root = dataset_root / folder / args.output_name
    if args.overwrite:
        safe_clear(out_root, dataset_root, args.output_name)
    out_audio = out_root / "audio"
    out_speech = out_root / "speech_only"
    out_audio.mkdir(parents=True, exist_ok=True)
    out_speech.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    source_stats: list[dict[str, Any]] = []
    for wav_path in sorted(input_dir.glob("*.wav")):
        audio, sr = librosa.load(wav_path.as_posix(), sr=args.sr, mono=True)
        audio = audio.astype(np.float32)
        if audio.size == 0:
            continue
        audio = audio - float(np.mean(audio))
        source_id = wav_path.stem
        speech_only, kept_ranges = extract_speech_only(audio, args.sr, model, args)
        speech_duration = speech_only.size / args.sr
        if speech_only.size:
            speech_path = out_speech / f"{source_id}_speech_only.wav"
            sf.write(speech_path.as_posix(), normalize_peak(speech_only), args.sr)
        else:
            speech_path = ""

        segment_rows = write_windows(speech_only, args.sr, source_id, label, wav_path, out_audio, args)
        rows.extend(segment_rows)
        source_stats.append(
            {
                "label": label,
                "source_id": source_id,
                "raw_path": wav_path.as_posix(),
                "speech_only_path": str(speech_path),
                "raw_duration_sec": round(audio.size / args.sr, 3),
                "speech_duration_sec": round(speech_duration, 3),
                "speech_ratio": round(speech_duration / max(audio.size / args.sr, 1e-9), 4),
                "vad_chunks_kept": len(kept_ranges),
                "segments": len(segment_rows),
            }
        )

    metadata_path = out_root / f"{metadata_label}_prod4s_metadata.csv"
    fields = [
        "audio_path",
        "segment_path",
        "label",
        "source",
        "source_type",
        "source_id",
        "speaker_id",
        "city",
        "source_url",
        "quality_reason",
        "dialect_strength",
        "raw_path",
        "is_clean",
        "start_sec",
        "end_sec",
        "duration_sec",
    ]
    with metadata_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    source_stats_path = out_root / f"{metadata_label}_prod4s_source_stats.csv"
    stat_fields = [
        "label",
        "source_id",
        "raw_path",
        "speech_only_path",
        "raw_duration_sec",
        "speech_duration_sec",
        "speech_ratio",
        "vad_chunks_kept",
        "segments",
    ]
    with source_stats_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=stat_fields)
        writer.writeheader()
        writer.writerows(source_stats)

    summary = {
        "label": label,
        "sources": len(source_stats),
        "segments": len(rows),
        "speech_hours": round(sum(s["speech_duration_sec"] for s in source_stats) / 3600.0, 4),
        "metadata_path": metadata_path.as_posix(),
        "source_stats_path": source_stats_path.as_posix(),
    }
    print(f"{label}: sources={summary['sources']}, segments={summary['segments']}, speech_hours={summary['speech_hours']}")
    return rows, summary


def write_combined_outputs(rows: list[dict[str, Any]], summaries: list[dict[str, Any]], args: argparse.Namespace) -> None:
    train_root = Path("train")
    train_root.mkdir(exist_ok=True)

    metadata_path = train_root / args.metadata_output
    fields = [
        "audio_path",
        "segment_path",
        "label",
        "source",
        "source_type",
        "source_id",
        "speaker_id",
        "city",
        "source_url",
        "quality_reason",
        "dialect_strength",
        "raw_path",
        "is_clean",
        "start_sec",
        "end_sec",
        "duration_sec",
    ]
    with metadata_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    counts = Counter(row["label"] for row in rows)
    source_counts: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        source_counts[row["label"]].add(row["source_id"])
    manifest = {
        "classes": sorted(counts),
        "stats": {
            "total_items": len(rows),
            "label_counts": dict(counts),
            "source_counts": {label: len(sources) for label, sources in source_counts.items()},
            "split_strategy": "all_items_unsplit_for_source_disjoint_builder",
            "segment_strategy": "strict_vad_speech_only_then_fixed_4s_stride2s",
            "window_sec": args.window_sec,
            "stride_sec": args.stride_sec,
            "input_name": args.input_name,
            "output_name": args.output_name,
        },
        "splits": {"train": rows, "val": [], "test": []},
    }
    manifest_path = train_root / args.manifest_output
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    report_path = train_root / args.report_output
    lines = [
        "# Prod 4s Overlap Data Report",
        "",
        "Bu çıktı `prod.txt` veri stratejisine göre üretildi: `clean_vocal_final` kaynakları, strict VAD, sıfır speech padding, RMS edge trim, 4 saniye window ve 2 saniye stride.",
        "",
        "## Sınıf Özeti",
        "",
        "| Sınıf | Source | Segment | Speech saat |",
        "|---|---:|---:|---:|",
    ]
    for summary in summaries:
        lines.append(
            f"| {summary['label']} | {summary['sources']} | {summary['segments']} | {summary['speech_hours']:.4f} |"
        )
    lines.extend(
        [
            "",
            f"Toplam segment: `{len(rows)}`",
            f"Combined metadata: `{metadata_path.as_posix()}`",
            f"All-items manifest: `{manifest_path.as_posix()}`",
            "",
            "Not: Bu aşamada eğitim yapılmadı. Source-disjoint manifest ve audit ayrı komutla üretilecek.",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build prod-style 4s/2s-overlap strict VAD speech segments.")
    parser.add_argument("--dataset-root", default="dataset", type=Path)
    parser.add_argument("--input-name", default="clean_vocal_final")
    parser.add_argument("--output-name", default="segments_prod4s_overlap")
    parser.add_argument("--sr", type=int, default=16000)
    parser.add_argument("--window-sec", type=float, default=4.0)
    parser.add_argument("--stride-sec", type=float, default=2.0)
    parser.add_argument("--vad-threshold", type=float, default=0.62)
    parser.add_argument("--min-speech-ms", type=int, default=220)
    parser.add_argument("--min-silence-ms", type=int, default=100)
    parser.add_argument("--min-chunk-sec", type=float, default=0.25)
    parser.add_argument("--edge-abs-rms", type=float, default=0.0035)
    parser.add_argument("--edge-rel-rms", type=float, default=0.08)
    parser.add_argument("--min-abs-mean", type=float, default=0.003)
    parser.add_argument("--drop-breath-like", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--metadata-output", default="metadata_prod4s_overlap_regional6.csv")
    parser.add_argument("--manifest-output", default="manifest_prod4s_overlap_regional6_all.json")
    parser.add_argument("--report-output", default="prod4s_overlap_data_report.md")
    args = parser.parse_args()

    model = load_silero_vad()
    all_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for folder, (label, metadata_label) in REGIONS.items():
        rows, summary = build_region(folder, label, metadata_label, args.dataset_root, model, args)
        all_rows.extend(rows)
        summaries.append(summary)

    write_combined_outputs(all_rows, summaries, args)
    print(f"TOTAL: sources={sum(s['sources'] for s in summaries)}, segments={len(all_rows)}")


if __name__ == "__main__":
    main()
