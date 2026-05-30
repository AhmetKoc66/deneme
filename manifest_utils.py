from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping


SPLITS = ("train", "val", "test")
REGIONAL_6_CLASSES = {
    "akdeniz",
    "dogu_anadolu",
    "ege",
    "ic_anadolu",
    "karadeniz",
    "trakya",
}


def load_manifest(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def manifest_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_source_id(audio_path: str, source: str | None = None) -> str:
    """Infer a source/video/speaker group id from existing file naming conventions.

    Scraped files are mostly named as <video_id>_seg0001.wav or <video_id>_16k.wav.
    Istanbul files may not follow that pattern, so the final fallback is the file stem.
    """
    path = Path(audio_path)
    stem = path.stem
    stem = re.sub(r"_seg\d+$", "", stem)
    stem = re.sub(r"_16k$", "", stem)
    stem = re.sub(r"[-_]?chunk\d+$", "", stem)
    if stem:
        return stem
    if source:
        return source
    return path.name


def normalize_item(item: Mapping[str, Any]) -> Dict[str, Any]:
    out = dict(item)
    out.setdefault("source_id", stable_source_id(str(out.get("audio_path", "")), out.get("source")))
    return out


def iter_items(manifest: Mapping[str, Any]) -> Iterable[tuple[str, Dict[str, Any]]]:
    for split in SPLITS:
        for item in manifest.get("splits", {}).get(split, []):
            yield split, normalize_item(item)


def class_counts(items: Iterable[Mapping[str, Any]]) -> Dict[str, int]:
    return dict(Counter(str(item["label"]) for item in items))


def source_split_map(manifest: Mapping[str, Any]) -> Dict[str, set[str]]:
    groups: Dict[str, set[str]] = defaultdict(set)
    for split, item in iter_items(manifest):
        groups[str(item["source_id"])].add(split)
    return groups


def filter_classes(manifest: Mapping[str, Any], classes: set[str]) -> Dict[str, Any]:
    splits: Dict[str, List[Dict[str, Any]]] = {}
    for split in SPLITS:
        splits[split] = [
            normalize_item(item)
            for item in manifest.get("splits", {}).get(split, [])
            if item.get("label") in classes
        ]
    labels = sorted({item["label"] for items in splits.values() for item in items})
    return {
        "classes": labels,
        "stats": {
            "total_items": sum(len(items) for items in splits.values()),
            "label_counts": class_counts(item for items in splits.values() for item in items),
            "train_items": len(splits["train"]),
            "val_items": len(splits["val"]),
            "test_items": len(splits["test"]),
        },
        "splits": splits,
    }

