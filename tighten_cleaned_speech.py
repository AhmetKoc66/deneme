from __future__ import annotations

import argparse
import csv
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


DEFAULT_CLASSES = ["akdeniz", "dogu", "ege", "ic_anadolu", "karadeniz", "trakya"]
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus"}


def frame_features(audio: np.ndarray, sr: int, frame_ms: float, hop_ms: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frame = int(sr * frame_ms / 1000)
    hop = int(sr * hop_ms / 1000)
    if len(audio) < frame:
        return np.array([]), np.array([]), np.array([])
    frames = librosa.util.frame(audio, frame_length=frame, hop_length=hop).T
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    zcr = np.mean(np.abs(np.diff(np.sign(frames), axis=1)) > 0, axis=1)
    flatness = librosa.feature.spectral_flatness(y=audio, n_fft=frame, hop_length=hop)[0][: len(rms)]
    return rms, zcr, flatness


def smooth_mask(mask: np.ndarray, min_keep_frames: int, max_gap_frames: int) -> np.ndarray:
    if mask.size == 0:
        return mask
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return mask

    regions: list[tuple[int, int]] = []
    start = int(idx[0])
    prev = int(idx[0])
    for value in idx[1:]:
        value = int(value)
        if value - prev <= max_gap_frames:
            prev = value
            continue
        if prev - start + 1 >= min_keep_frames:
            regions.append((start, prev))
        start = value
        prev = value
    if prev - start + 1 >= min_keep_frames:
        regions.append((start, prev))

    out = np.zeros_like(mask, dtype=bool)
    for start, end in regions:
        out[start : end + 1] = True
    return out


def remove_filler_like_frames(
    speech_mask: np.ndarray,
    rms: np.ndarray,
    zcr: np.ndarray,
    flatness: np.ndarray,
    min_filler_sec: float,
    hop_ms: float,
) -> np.ndarray:
    """Remove long, steady, vowel-like low-information regions.

    This is a DSP heuristic, not ASR. It catches many long "eee/aaa" stalls by
    looking for sustained voiced energy with very low zero-crossing and very
    stable RMS. It intentionally only removes longer regions.
    """
    if speech_mask.size == 0:
        return speech_mask
    min_frames = max(1, int(min_filler_sec * 1000 / hop_ms))
    local = np.zeros_like(speech_mask, dtype=bool)
    voiced = speech_mask & (zcr < 0.045) & (flatness < 0.08)

    idx = np.flatnonzero(voiced)
    if idx.size == 0:
        return speech_mask
    start = int(idx[0])
    prev = int(idx[0])
    for value in idx[1:]:
        value = int(value)
        if value - prev <= 1:
            prev = value
            continue
        if prev - start + 1 >= min_frames:
            segment = rms[start : prev + 1]
            if float(np.std(segment) / (np.mean(segment) + 1e-12)) < 0.18:
                local[start : prev + 1] = True
        start = value
        prev = value
    if prev - start + 1 >= min_frames:
        segment = rms[start : prev + 1]
        if float(np.std(segment) / (np.mean(segment) + 1e-12)) < 0.18:
            local[start : prev + 1] = True

    return speech_mask & ~local


def mask_to_audio(audio: np.ndarray, mask: np.ndarray, sr: int, frame_ms: float, hop_ms: float, pad_ms: float) -> np.ndarray:
    frame = int(sr * frame_ms / 1000)
    hop = int(sr * hop_ms / 1000)
    pad = int(sr * pad_ms / 1000)
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return np.array([], dtype=np.float32)

    chunks: list[np.ndarray] = []
    start = int(idx[0])
    prev = int(idx[0])
    for value in idx[1:]:
        value = int(value)
        if value - prev <= 1:
            prev = value
            continue
        a = max(0, start * hop - pad)
        b = min(len(audio), prev * hop + frame + pad)
        chunks.append(audio[a:b])
        start = value
        prev = value
    a = max(0, start * hop - pad)
    b = min(len(audio), prev * hop + frame + pad)
    chunks.append(audio[a:b])

    if not chunks:
        return np.array([], dtype=np.float32)
    # Keep short natural breaks between stitched speech islands.
    gap = np.zeros(int(sr * 0.08), dtype=np.float32)
    out = chunks[0].astype(np.float32)
    for chunk in chunks[1:]:
        out = np.concatenate([out, gap, chunk.astype(np.float32)])
    peak = float(np.max(np.abs(out)) + 1e-12)
    if peak > 0.98:
        out = out / peak * 0.98
    return out


def tighten_file(
    in_path: Path,
    out_path: Path,
    sr: int,
    frame_ms: float,
    hop_ms: float,
    pad_ms: float,
    energy_floor: float,
    energy_ratio: float,
    min_speech_sec: float,
    max_gap_sec: float,
    remove_fillers: bool,
    min_filler_sec: float,
    overwrite: bool,
) -> dict[str, str]:
    if out_path.exists() and not overwrite:
        return {"status": "skipped", "input_sec": "", "output_sec": "", "kept_ratio": ""}

    audio, _ = librosa.load(in_path.as_posix(), sr=sr, mono=True)
    if audio.size == 0:
        return {"status": "empty", "input_sec": "0", "output_sec": "0", "kept_ratio": "0"}
    rms, zcr, flatness = frame_features(audio, sr, frame_ms, hop_ms)
    if rms.size == 0:
        return {"status": "too_short", "input_sec": f"{len(audio)/sr:.3f}", "output_sec": "0", "kept_ratio": "0"}

    noise_floor = float(np.percentile(rms, 30))
    threshold = max(energy_floor, noise_floor * energy_ratio)
    speech = (rms >= threshold) & (zcr < 0.30)
    speech = smooth_mask(
        speech,
        min_keep_frames=max(1, int(min_speech_sec * 1000 / hop_ms)),
        max_gap_frames=max(1, int(max_gap_sec * 1000 / hop_ms)),
    )
    if remove_fillers:
        speech = remove_filler_like_frames(speech, rms, zcr, flatness, min_filler_sec, hop_ms)

    tightened = mask_to_audio(audio, speech, sr, frame_ms, hop_ms, pad_ms)
    input_sec = len(audio) / sr
    output_sec = len(tightened) / sr if tightened.size else 0.0
    if output_sec < 1.0:
        return {"status": "no_speech", "input_sec": f"{input_sec:.3f}", "output_sec": f"{output_sec:.3f}", "kept_ratio": "0"}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_path, tightened, sr, subtype="PCM_16")
    return {
        "status": "ok",
        "input_sec": f"{input_sec:.3f}",
        "output_sec": f"{output_sec:.3f}",
        "kept_ratio": f"{output_sec / max(input_sec, 1e-9):.4f}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Remove pauses and long filler-like stalls from cleaned raw audio.")
    parser.add_argument("--dataset-root", default="dataset", type=Path)
    parser.add_argument("--classes", nargs="*", default=DEFAULT_CLASSES)
    parser.add_argument("--input-name", default="cleaned_data")
    parser.add_argument("--output-name", default="tight_cleaned_data")
    parser.add_argument("--sr", type=int, default=16000)
    parser.add_argument("--frame-ms", type=float, default=30)
    parser.add_argument("--hop-ms", type=float, default=10)
    parser.add_argument("--pad-ms", type=float, default=80)
    parser.add_argument("--energy-floor", type=float, default=0.006)
    parser.add_argument("--energy-ratio", type=float, default=1.35)
    parser.add_argument("--min-speech-sec", type=float, default=0.35)
    parser.add_argument("--max-gap-sec", type=float, default=0.22)
    parser.add_argument("--remove-fillers", action="store_true")
    parser.add_argument("--min-filler-sec", type=float, default=0.55)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    for label in args.classes:
        data_root = args.dataset_root / label / "data"
        input_dir = data_root / args.input_name
        output_dir = data_root / args.output_name
        if not input_dir.exists():
            continue
        rows: list[dict[str, str]] = []
        files = sorted(path for path in input_dir.iterdir() if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS)
        for index, in_path in enumerate(files, start=1):
            out_path = output_dir / f"{in_path.stem}_final.wav"
            result = tighten_file(
                in_path=in_path,
                out_path=out_path,
                sr=args.sr,
                frame_ms=args.frame_ms,
                hop_ms=args.hop_ms,
                pad_ms=args.pad_ms,
                energy_floor=args.energy_floor,
                energy_ratio=args.energy_ratio,
                min_speech_sec=args.min_speech_sec,
                max_gap_sec=args.max_gap_sec,
                remove_fillers=args.remove_fillers,
                min_filler_sec=args.min_filler_sec,
                overwrite=args.overwrite,
            )
            rows.append({"label": label, "input_path": in_path.as_posix(), "output_path": out_path.as_posix(), **result})
            print(f"{label}: {index}/{len(files)} {in_path.name} -> {result['status']} kept={result.get('kept_ratio', '')}", flush=True)

        if rows:
            output_dir.mkdir(parents=True, exist_ok=True)
            manifest = output_dir / "tight_cleaned_manifest.csv"
            with manifest.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)


if __name__ == "__main__":
    main()
