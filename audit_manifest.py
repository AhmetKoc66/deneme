from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import wave
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from train.manifest_utils import SPLITS, load_manifest, normalize_item, stable_source_id


def _paths_for_split(manifest: Dict[str, Any], split: str) -> set[str]:
    return {str(Path(item["audio_path"])) for item in manifest.get("splits", {}).get(split, [])}


def _basenames_for_split(manifest: Dict[str, Any], split: str) -> set[str]:
    return {Path(item["audio_path"]).name for item in manifest.get("splits", {}).get(split, [])}


def _source_ids_for_split(manifest: Dict[str, Any], split: str) -> set[str]:
    return {
        str(normalize_item(item)["source_id"])
        for item in manifest.get("splits", {}).get(split, [])
    }


def _pairwise_overlaps(by_split: Dict[str, set[str]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    for left, right in pairs:
        out[f"{left}_{right}"] = len(by_split[left] & by_split[right])
    return out


def _quick_audio_fingerprint(path: Path) -> str | None:
    """Small near-duplicate proxy using wav headers and evenly sampled PCM bytes."""
    if not path.exists() or path.suffix.lower() != ".wav":
        return None
    try:
        with wave.open(str(path), "rb") as wf:
            frames = wf.getnframes()
            sr = wf.getframerate()
            channels = wf.getnchannels()
            width = wf.getsampwidth()
            if frames == 0:
                return None
            offsets = [0, max(0, frames // 3), max(0, (2 * frames) // 3)]
            h = hashlib.sha1(f"{sr}:{channels}:{width}:{frames}".encode("utf-8"))
            for offset in offsets:
                wf.setpos(offset)
                h.update(wf.readframes(min(1600, frames - offset)))
            return h.hexdigest()
    except Exception:
        return None


def audit_manifest(manifest_path: Path, near_duplicate_limit: int = 0) -> Dict[str, Any]:
    manifest = load_manifest(manifest_path)
    report: Dict[str, Any] = {
        "manifest": str(manifest_path),
        "stats": manifest.get("stats", {}),
        "classes": manifest.get("classes", []),
    }

    report["path_overlap"] = _pairwise_overlaps({s: _paths_for_split(manifest, s) for s in SPLITS})
    report["basename_overlap"] = _pairwise_overlaps({s: _basenames_for_split(manifest, s) for s in SPLITS})
    report["source_id_overlap"] = _pairwise_overlaps({s: _source_ids_for_split(manifest, s) for s in SPLITS})

    source_splits: Dict[str, set[str]] = defaultdict(set)
    source_labels: Dict[str, Counter[str]] = defaultdict(Counter)
    duplicate_paths: Counter[str] = Counter()
    split_counts: Dict[str, Counter[str]] = {}
    for split in SPLITS:
        split_counts[split] = Counter()
        for raw_item in manifest.get("splits", {}).get(split, []):
            item = normalize_item(raw_item)
            source_id = str(item["source_id"])
            label = str(item["label"])
            source_splits[source_id].add(split)
            source_labels[source_id][label] += 1
            duplicate_paths[str(Path(item["audio_path"]))] += 1
            split_counts[split][label] += 1

    report["split_label_counts"] = {split: dict(counts) for split, counts in split_counts.items()}
    report["duplicate_path_count"] = sum(1 for count in duplicate_paths.values() if count > 1)
    report["sources_crossing_splits"] = sum(1 for splits in source_splits.values() if len(splits) > 1)
    report["sources_with_multiple_labels"] = sum(1 for labels in source_labels.values() if len(labels) > 1)

    if near_duplicate_limit > 0:
        fp_splits: Dict[str, set[str]] = defaultdict(set)
        checked = 0
        for split in SPLITS:
            for item in manifest.get("splits", {}).get(split, []):
                if checked >= near_duplicate_limit:
                    break
                fp = _quick_audio_fingerprint(Path(item["audio_path"]))
                checked += 1
                if fp:
                    fp_splits[fp].add(split)
            if checked >= near_duplicate_limit:
                break
        report["near_duplicate_audio"] = {
            "checked": checked,
            "fingerprints_crossing_splits": sum(1 for splits in fp_splits.values() if len(splits) > 1),
        }
    else:
        report["near_duplicate_audio"] = {"checked": 0, "fingerprints_crossing_splits": None}

    report["passes_quality_gate"] = (
        all(value == 0 for value in report["path_overlap"].values())
        and all(value == 0 for value in report["source_id_overlap"].values())
        and report["duplicate_path_count"] == 0
        and report["sources_crossing_splits"] == 0
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit manifest leakage across train/val/test.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", default="")
    parser.add_argument("--near-duplicate-limit", type=int, default=0)
    args = parser.parse_args()

    report = audit_manifest(Path(args.manifest), args.near_duplicate_limit)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

