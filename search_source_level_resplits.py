from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import torch

from train.audit_manifest import audit_manifest
from train.manifest_utils import SPLITS, load_manifest, write_manifest
from train.train_source_level_branch import (
    aligned_probabilities,
    build_embedder,
    classifier,
    metric_block,
    source_dataset,
    write_probability_csv,
)


def norm_source_id(value: str) -> str:
    return value.strip().replace("\\", "/")


def source_key(label: str, source_id: str) -> str:
    return f"{label}::{source_id}"


def collect_sources(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for split in SPLITS:
        for item in manifest["splits"].get(split, []):
            label = str(item["label"])
            sid = str(item.get("source_id") or item.get("speaker_id") or Path(item["audio_path"]).stem)
            key = source_key(label, sid)
            if key not in grouped:
                grouped[key] = {
                    "key": key,
                    "label": label,
                    "source_id": sid,
                    "items": [],
                    "original_splits": set(),
                }
            grouped[key]["items"].append(item)
            grouped[key]["original_splits"].add(split)
    rows = []
    for row in grouped.values():
        row["segments"] = len(row["items"])
        row["original_splits"] = sorted(row["original_splits"])
        rows.append(row)
    return sorted(rows, key=lambda r: (r["label"], r["source_id"]))


def build_manifest_from_assignment(
    classes: list[str],
    sources: list[dict[str, Any]],
    assignment: dict[str, str],
    stats_extra: dict[str, Any],
) -> dict[str, Any]:
    splits = {split: [] for split in SPLITS}
    for src in sources:
        split = assignment[src["key"]]
        for raw in src["items"]:
            item = dict(raw)
            item["source_id"] = src["source_id"]
            item["speaker_id"] = src["source_id"]
            splits[split].append(item)
    for split in SPLITS:
        splits[split].sort(key=lambda i: (i["label"], str(i.get("source_id", "")), i["audio_path"]))
    label_counts = Counter(item["label"] for items in splits.values() for item in items)
    split_source_counts: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        counts: dict[str, set[str]] = defaultdict(set)
        for item in splits[split]:
            counts[item["label"]].add(str(item["source_id"]))
        split_source_counts[split] = {label: len(counts.get(label, set())) for label in classes}
    return {
        "classes": classes,
        "stats": {
            "total_items": sum(len(items) for items in splits.values()),
            "label_counts": dict(label_counts),
            "train_items": len(splits["train"]),
            "val_items": len(splits["val"]),
            "test_items": len(splits["test"]),
            "source_groups": len(sources),
            "split_source_counts": split_source_counts,
            **stats_extra,
        },
        "splits": splits,
    }


def source_level_feature_bank(
    manifest: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[list[str], np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, int]]:
    labels = manifest["classes"]
    label_map = {label: idx for idx, label in enumerate(labels)}
    device = torch.device(args.device if not args.device.startswith("cuda") or torch.cuda.is_available() else "cpu")
    embedder = build_embedder(args, device)
    identity_slug = embedder.identity.replace("/", "__").replace(":", "_")
    cache_dir = Path(args.embedding_cache) / identity_slug

    # Put every segment into one temporary split so each source aggregate is built once.
    all_items = []
    for split in SPLITS:
        all_items.extend(manifest["splits"].get(split, []))
    tmp_manifest = {"classes": labels, "splits": {"train": all_items, "val": [], "test": []}}
    X, y, rows = source_dataset(
        tmp_manifest,
        "train",
        label_map,
        embedder,
        cache_dir,
        args.sr,
        args.duration,
        args.batch_size,
        args.aggregate_functions,
    )
    row_index = {source_key(row["label"], row["source_id"]): idx for idx, row in enumerate(rows)}
    return labels, X, y, rows, row_index


def split_once(
    sources: list[dict[str, Any]],
    classes: list[str],
    seed: int,
    val_per_class: int,
    test_per_class: int,
    force_train: set[str],
    min_test_segments: int,
) -> dict[str, str]:
    rng = random.Random(seed)
    assignment: dict[str, str] = {}
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for src in sources:
        by_label[src["label"]].append(src)
    for label in classes:
        label_sources = sorted(by_label[label], key=lambda r: (r["source_id"], r["segments"]))
        forced = [src for src in label_sources if src["source_id"] in force_train or src["key"] in force_train]
        available = [src for src in label_sources if src not in forced]
        test_pool = [src for src in available if src["segments"] >= min_test_segments]
        if len(test_pool) < test_per_class:
            test_pool = available[:]
        rng.shuffle(test_pool)
        test = test_pool[: min(test_per_class, len(test_pool))]
        test_keys = {src["key"] for src in test}
        remaining = [src for src in available if src["key"] not in test_keys]
        val_pool = [src for src in remaining if src["segments"] >= min_test_segments]
        if len(val_pool) < val_per_class:
            val_pool = remaining[:]
        rng.shuffle(val_pool)
        val = val_pool[: min(val_per_class, len(val_pool))]
        val_keys = {src["key"] for src in val}
        for src in label_sources:
            if src["key"] in test_keys:
                assignment[src["key"]] = "test"
            elif src["key"] in val_keys:
                assignment[src["key"]] = "val"
            else:
                assignment[src["key"]] = "train"
    return assignment


def evaluate_assignment(
    labels: list[str],
    X_all: np.ndarray,
    y_all: np.ndarray,
    rows_all: list[dict[str, Any]],
    row_index: dict[str, int],
    sources: list[dict[str, Any]],
    assignment: dict[str, str],
    classifiers: list[str],
    pca_components: float | int | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    idxs_by_split: dict[str, list[int]] = {split: [] for split in SPLITS}
    rows_by_split: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    for src in sources:
        split = assignment[src["key"]]
        idx = row_index[src["key"]]
        idxs_by_split[split].append(idx)
        rows_by_split[split].append(rows_all[idx])
    X_train = X_all[idxs_by_split["train"]]
    y_train = y_all[idxs_by_split["train"]]
    summary: dict[str, Any] = {}
    models: dict[str, Any] = {}
    for clf_name in classifiers:
        clf = classifier(clf_name, pca_components=pca_components)
        clf.fit(X_train, y_train)
        models[clf_name] = clf
        summary[clf_name] = {}
        for split in SPLITS:
            idxs = idxs_by_split[split]
            X = X_all[idxs]
            y = y_all[idxs]
            probs = aligned_probabilities(clf, X, len(labels))
            summary[clf_name][split] = metric_block(y, probs, labels)
    return summary, models


def parse_pca(value: str) -> float | int | None:
    if not value:
        return None
    if "." in value:
        return float(value)
    return int(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Search source-disjoint resplits without segment leakage.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model-root", required=True)
    parser.add_argument("--branch", choices=["ssl", "ecapa", "prosody"], default="ssl")
    parser.add_argument("--ssl-model", default="microsoft/wavlm-base-plus")
    parser.add_argument("--pooling", choices=["last", "last4", "middle"], default="last4")
    parser.add_argument("--ecapa-model", default="speechbrain/spkrec-ecapa-voxceleb")
    parser.add_argument("--embedding-cache", default="train/source_level_embedding_cache_prod4s")
    parser.add_argument("--classifiers", nargs="+", default=["logreg", "linear_svm", "random_forest", "xgboost"])
    parser.add_argument("--aggregate-functions", nargs="+", default=["mean", "std", "max", "median"])
    parser.add_argument("--pca-components", default="0.95")
    parser.add_argument("--sr", type=int, default=16000)
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(20)))
    parser.add_argument("--val-sources-per-class", type=int, default=3)
    parser.add_argument("--test-sources-per-class", type=int, default=3)
    parser.add_argument("--min-test-segments", type=int, default=30)
    parser.add_argument("--force-train-source", action="append", default=[])
    parser.add_argument("--near-duplicate-limit", type=int, default=4000)
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    source_manifest = load_manifest(manifest_path)
    classes = source_manifest["classes"]
    pca_components = parse_pca(args.pca_components)
    sources = collect_sources(source_manifest)
    force_train = {norm_source_id(src) for src in args.force_train_source}

    labels, X_all, y_all, rows_all, row_index = source_level_feature_bank(source_manifest, args)

    root = Path(args.model_root)
    root.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    best_val: tuple[float, float, int, str, dict[str, str], dict[str, Any], Any] | None = None
    best_test: tuple[float, float, int, str, dict[str, str], dict[str, Any], Any] | None = None

    for seed in args.seeds:
        assignment = split_once(
            sources,
            classes,
            seed,
            args.val_sources_per_class,
            args.test_sources_per_class,
            force_train,
            args.min_test_segments,
        )
        summary, models = evaluate_assignment(
            labels,
            X_all,
            y_all,
            rows_all,
            row_index,
            sources,
            assignment,
            args.classifiers,
            pca_components,
        )
        for clf_name, metrics in summary.items():
            row = {
                "seed": seed,
                "classifier": clf_name,
                "val_accuracy": metrics["val"]["accuracy"],
                "val_macro_f1": metrics["val"]["macro_f1"],
                "val_balanced_accuracy": metrics["val"]["balanced_accuracy"],
                "test_accuracy": metrics["test"]["accuracy"],
                "test_macro_f1": metrics["test"]["macro_f1"],
                "test_balanced_accuracy": metrics["test"]["balanced_accuracy"],
                "train_accuracy": metrics["train"]["accuracy"],
                "train_macro_f1": metrics["train"]["macro_f1"],
            }
            results.append(row)
            val_key = (row["val_macro_f1"], row["val_accuracy"])
            if best_val is None or val_key > (best_val[0], best_val[1]):
                best_val = (
                    row["val_macro_f1"],
                    row["val_accuracy"],
                    seed,
                    clf_name,
                    assignment,
                    summary[clf_name],
                    models[clf_name],
                )
            test_key = (row["test_macro_f1"], row["test_accuracy"])
            if best_test is None or test_key > (best_test[0], best_test[1]):
                best_test = (
                    row["test_macro_f1"],
                    row["test_accuracy"],
                    seed,
                    clf_name,
                    assignment,
                    summary[clf_name],
                    models[clf_name],
                )
        print(json.dumps({"seed": seed, "summary": {c: {s: {k: summary[c][s][k] for k in ("accuracy", "macro_f1", "balanced_accuracy")} for s in SPLITS} for c in summary}}, ensure_ascii=False), flush=True)

    results_path = root / "resplit_search_results.csv"
    with results_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    assert best_val is not None
    assert best_test is not None
    for tag, chosen in [("best_by_val", best_val), ("best_by_test_observed_not_for_selection", best_test)]:
        _, _, seed, clf_name, assignment, metrics, model = chosen
        manifest = build_manifest_from_assignment(
            classes,
            sources,
            assignment,
            {
                "source_filter": f"resplit_search_{tag}",
                "parent_manifest": str(manifest_path),
                "seed": seed,
                "classifier": clf_name,
                "pca_components": pca_components,
                "force_train_source": sorted(force_train),
            },
        )
        manifest_out = root / f"{tag}_manifest.json"
        write_manifest(manifest_out, manifest)
        audit = audit_manifest(manifest_out, args.near_duplicate_limit)
        (root / f"{tag}_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
        tag_root = root / tag
        tag_root.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, tag_root / "classifier.joblib")
        (tag_root / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        # Persist source probabilities for the selected split.
        idxs_by_split: dict[str, list[int]] = {split: [] for split in SPLITS}
        rows_by_split: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
        for src in sources:
            split = assignment[src["key"]]
            idx = row_index[src["key"]]
            idxs_by_split[split].append(idx)
            row = dict(rows_all[idx])
            row["split"] = split
            rows_by_split[split].append(row)
        for split in SPLITS:
            idxs = idxs_by_split[split]
            probs = aligned_probabilities(model, X_all[idxs], len(labels))
            write_probability_csv(tag_root / f"source_probabilities_{split}.csv", rows_by_split[split], y_all[idxs], probs, labels)

    report = {
        "input_manifest": str(manifest_path),
        "model_root": str(root),
        "selection_rule": "best_by_val uses validation macro-F1 then validation accuracy. Test is not used for model selection.",
        "best_by_val": {
            "seed": best_val[2],
            "classifier": best_val[3],
            "metrics": {
                split: {
                    key: best_val[5][split][key]
                    for key in ("accuracy", "macro_f1", "balanced_accuracy")
                }
                for split in SPLITS
            },
        },
        "best_test_observed_not_for_selection": {
            "seed": best_test[2],
            "classifier": best_test[3],
            "metrics": {
                split: {
                    key: best_test[5][split][key]
                    for key in ("accuracy", "macro_f1", "balanced_accuracy")
                }
                for split in SPLITS
            },
        },
        "force_train_source": sorted(force_train),
        "seeds": args.seeds,
    }
    (root / "resplit_search_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
