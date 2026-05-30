from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import librosa
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from train.manifest_utils import SPLITS, load_manifest


def load_fixed_audio(path: Path, sr: int, duration: float) -> np.ndarray:
    audio, source_sr = sf.read(path.as_posix(), always_2d=False)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if source_sr != sr and audio.size:
        divisor = math.gcd(int(source_sr), int(sr))
        audio = resample_poly(audio, sr // divisor, source_sr // divisor).astype(np.float32)
    target = int(sr * duration)
    if audio.shape[0] < target:
        audio = np.pad(audio, (0, target - audio.shape[0]))
    elif audio.shape[0] > target:
        start = max(0, (audio.shape[0] - target) // 2)
        audio = audio[start : start + target]
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0:
        audio = audio / peak
    return audio.astype(np.float32)


def cache_key(path: Path, identity: str, sr: int, duration: float) -> str:
    raw = f"{path.as_posix()}::{identity}::{sr}::{duration}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


class SSLEmbedder:
    def __init__(self, model_name: str, pooling: str, sr: int, duration: float, device: torch.device, fp16: bool) -> None:
        try:
            from transformers import AutoFeatureExtractor, AutoModel
        except ImportError as exc:
            raise SystemExit("Install transformers first: pip install transformers") from exc
        self.model_name = model_name
        self.pooling = pooling
        self.sr = sr
        self.duration = duration
        self.device = device
        self.fp16 = fp16 and device.type == "cuda"
        self.extractor = AutoFeatureExtractor.from_pretrained(model_name)
        try:
            self.model = AutoModel.from_pretrained(model_name, output_hidden_states=True, use_safetensors=True)
        except Exception:
            self.model = AutoModel.from_pretrained(model_name, output_hidden_states=True)
        self.model = self.model.to(device).eval()

    @property
    def identity(self) -> str:
        return f"ssl::{self.model_name}::{self.pooling}"

    def embed_batch(self, paths: list[Path]) -> np.ndarray:
        audios = [load_fixed_audio(path, self.sr, self.duration) for path in paths]
        inputs = self.extractor(audios, sampling_rate=self.sr, return_tensors="pt", padding=True)
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=self.fp16):
                out = self.model(**inputs, output_hidden_states=True)
        if self.pooling == "last":
            hidden = out.last_hidden_state
        elif self.pooling == "middle" and getattr(out, "hidden_states", None):
            hidden = out.hidden_states[len(out.hidden_states) // 2]
        elif self.pooling == "last4" and getattr(out, "hidden_states", None):
            hidden = torch.stack(out.hidden_states[-4:], dim=0).mean(dim=0)
        else:
            hidden = out.last_hidden_state
        return hidden.mean(dim=1).detach().cpu().numpy().astype(np.float32)


class ECAPAEmbedder:
    def __init__(self, model_name: str, sr: int, duration: float, device: torch.device, savedir: Path) -> None:
        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError:
            try:
                from speechbrain.pretrained import EncoderClassifier
            except ImportError as exc:
                raise SystemExit("Install speechbrain first: pip install speechbrain") from exc
        self.model_name = model_name
        self.sr = sr
        self.duration = duration
        self.device = device
        self.classifier = EncoderClassifier.from_hparams(
            source=model_name,
            savedir=savedir.as_posix(),
            run_opts={"device": str(device)},
        )

    @property
    def identity(self) -> str:
        return f"ecapa::{self.model_name}"

    def embed_batch(self, paths: list[Path]) -> np.ndarray:
        embs: list[np.ndarray] = []
        for path in paths:
            audio = load_fixed_audio(path, self.sr, self.duration)
            wav = torch.tensor(audio, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                emb = self.classifier.encode_batch(wav).squeeze().detach().cpu().numpy()
            embs.append(np.asarray(emb, dtype=np.float32).reshape(-1))
        return np.stack(embs).astype(np.float32)


class ProsodyEmbedder:
    def __init__(self, sr: int, duration: float) -> None:
        self.sr = sr
        self.duration = duration

    @property
    def identity(self) -> str:
        return "prosody::librosa_v1"

    def embed_batch(self, paths: list[Path]) -> np.ndarray:
        return np.stack([self._features(path) for path in paths]).astype(np.float32)

    def _features(self, path: Path) -> np.ndarray:
        y = load_fixed_audio(path, self.sr, self.duration)
        hop = 256
        rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0]
        zcr = librosa.feature.zero_crossing_rate(y, frame_length=1024, hop_length=hop)[0]
        centroid = librosa.feature.spectral_centroid(y=y, sr=self.sr, hop_length=hop)[0]
        bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=self.sr, hop_length=hop)[0]
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=self.sr, hop_length=hop)[0]
        try:
            f0 = librosa.yin(y, fmin=50, fmax=500, sr=self.sr, hop_length=hop)
            f0 = f0[np.isfinite(f0)]
        except Exception:
            f0 = np.array([], dtype=np.float32)
        rms_floor = max(float(np.percentile(rms, 25)) * 0.5, 1e-4) if rms.size else 1e-4
        pause_ratio = float(np.mean(rms < rms_floor)) if rms.size else 1.0
        voiced_ratio = float(f0.size / max(len(rms), 1))
        parts = [
            stats(rms),
            stats(zcr),
            stats(centroid),
            stats(bandwidth),
            stats(rolloff),
            stats(f0),
            np.array([pause_ratio, voiced_ratio], dtype=np.float32),
        ]
        return np.concatenate(parts).astype(np.float32)


def stats(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return np.zeros(5, dtype=np.float32)
    return np.array(
        [
            float(np.mean(values)),
            float(np.std(values)),
            float(np.min(values)),
            float(np.max(values)),
            float(np.median(values)),
        ],
        dtype=np.float32,
    )


def segment_embeddings(
    items: list[dict[str, Any]],
    embedder: Any,
    cache_dir: Path,
    sr: int,
    duration: float,
    batch_size: int,
) -> np.ndarray:
    cache_dir.mkdir(parents=True, exist_ok=True)
    out: list[np.ndarray | None] = [None] * len(items)
    pending: list[tuple[int, Path, Path]] = []
    for index, item in enumerate(items):
        path = Path(item["audio_path"])
        npy = cache_dir / f"{cache_key(path, embedder.identity, sr, duration)}.npy"
        if npy.exists():
            out[index] = np.load(npy).astype(np.float32)
        else:
            pending.append((index, path, npy))
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        embs = embedder.embed_batch([path for _, path, _ in batch])
        for emb, (index, _, npy) in zip(embs, batch):
            np.save(npy, emb.astype(np.float32))
            out[index] = emb.astype(np.float32)
    return np.stack([emb for emb in out if emb is not None]).astype(np.float32)


def aggregate(values: np.ndarray, functions: list[str]) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for fn in functions:
        if fn == "mean":
            chunks.append(values.mean(axis=0))
        elif fn == "std":
            chunks.append(values.std(axis=0))
        elif fn == "max":
            chunks.append(values.max(axis=0))
        elif fn == "median":
            chunks.append(np.median(values, axis=0))
        else:
            raise ValueError(f"Unknown aggregate function: {fn}")
    chunks.append(np.array([float(values.shape[0])], dtype=np.float32))
    return np.concatenate(chunks).astype(np.float32)


def source_dataset(
    manifest: dict[str, Any],
    split: str,
    label_map: dict[str, int],
    embedder: Any,
    cache_dir: Path,
    sr: int,
    duration: float,
    batch_size: int,
    aggregate_functions: list[str],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    items = manifest["splits"][split]
    embeddings = segment_embeddings(items, embedder, cache_dir, sr, duration, batch_size)
    grouped: dict[str, list[int]] = defaultdict(list)
    row_by_key: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(items):
        source_id = item.get("source_id") or item.get("speaker_id") or Path(item["audio_path"]).stem
        key = f"{item['label']}::{source_id}"
        grouped[key].append(index)
        row_by_key[key] = {"split": split, "label": item["label"], "source_id": source_id}
    X: list[np.ndarray] = []
    y: list[int] = []
    rows: list[dict[str, Any]] = []
    for key, idxs in sorted(grouped.items()):
        row = row_by_key[key]
        X.append(aggregate(embeddings[idxs], aggregate_functions))
        y.append(label_map[row["label"]])
        rows.append({**row, "segments": len(idxs)})
    return np.stack(X).astype(np.float32), np.array(y, dtype=np.int64), rows


def classifier(name: str, pca_components: float | int | None = None):
    steps: list[Any] = [StandardScaler()]
    if pca_components is not None:
        steps.append(PCA(n_components=pca_components, svd_solver="full", random_state=42))
    if name == "logreg":
        return make_pipeline(*steps, LogisticRegression(max_iter=3000, class_weight="balanced", n_jobs=-1))
    if name == "linear_svm":
        return make_pipeline(*steps, SVC(kernel="linear", class_weight="balanced", probability=True, max_iter=12000))
    if name == "mlp":
        return make_pipeline(
            *steps,
            MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=800, early_stopping=True, random_state=42),
        )
    if name == "random_forest":
        estimator = RandomForestClassifier(n_estimators=500, class_weight="balanced", n_jobs=-1, random_state=42)
        return make_pipeline(*steps, estimator) if pca_components is not None else estimator
    if name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise SystemExit("Install xgboost first or omit --classifiers xgboost") from exc
        estimator = XGBClassifier(
            n_estimators=250,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=42,
        )
        return make_pipeline(*steps, estimator) if pca_components is not None else estimator
    raise ValueError(f"Unknown classifier: {name}")


def aligned_probabilities(model: Any, X: np.ndarray, n_classes: int) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        raw = model.predict_proba(X)
        classes = getattr(model, "classes_", np.arange(raw.shape[1]))
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        raw = np.exp(scores - scores.max(axis=1, keepdims=True))
        raw = raw / raw.sum(axis=1, keepdims=True)
        classes = getattr(model, "classes_", np.arange(raw.shape[1]))
    else:
        raise ValueError("Classifier has no probability or decision output.")
    out = np.zeros((X.shape[0], n_classes), dtype=np.float64)
    for col, cls in enumerate(classes):
        out[:, int(cls)] = raw[:, col]
    row_sum = out.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return out / row_sum


def metric_block(y_true: np.ndarray, probs: np.ndarray, labels: list[str]) -> dict[str, Any]:
    y_pred = probs.argmax(axis=1)
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=list(range(len(labels))),
            target_names=labels,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(len(labels)))).tolist(),
    }


def write_probability_csv(path: Path, rows: list[dict[str, Any]], y_true: np.ndarray, probs: np.ndarray, labels: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["split", "label", "source_id", "segments", "prediction", "correct", "confidence"] + [f"prob_{label}" for label in labels]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row, true, prob in zip(rows, y_true, probs):
            pred = int(np.argmax(prob))
            out = {
                **row,
                "prediction": labels[pred],
                "correct": pred == int(true),
                "confidence": float(prob[pred]),
            }
            for idx, label in enumerate(labels):
                out[f"prob_{label}"] = float(prob[idx])
            writer.writerow(out)


def build_embedder(args: argparse.Namespace, device: torch.device):
    if args.branch == "ssl":
        return SSLEmbedder(args.ssl_model, args.pooling, args.sr, args.duration, device, args.fp16)
    if args.branch == "ecapa":
        return ECAPAEmbedder(args.ecapa_model, args.sr, args.duration, device, Path(args.embedding_cache) / "speechbrain")
    if args.branch == "prosody":
        return ProsodyEmbedder(args.sr, args.duration)
    raise ValueError(f"Unknown branch: {args.branch}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train source-level audio branch classifiers.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model-root", required=True)
    parser.add_argument("--branch", choices=["ssl", "ecapa", "prosody"], required=True)
    parser.add_argument("--ssl-model", default="microsoft/wavlm-base-plus")
    parser.add_argument("--pooling", choices=["last", "last4", "middle"], default="last4")
    parser.add_argument("--ecapa-model", default="speechbrain/spkrec-ecapa-voxceleb")
    parser.add_argument("--embedding-cache", default="train/source_level_embedding_cache")
    parser.add_argument("--classifiers", nargs="+", default=["logreg", "linear_svm", "random_forest", "mlp"])
    parser.add_argument("--aggregate-functions", nargs="+", default=["mean", "std", "max", "median"])
    parser.add_argument(
        "--pca-components",
        default="",
        help="Optional PCA before classifiers. Use a float variance ratio like 0.95 or an integer component count.",
    )
    parser.add_argument("--sr", type=int, default=16000)
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args()
    pca_components: float | int | None = None
    if args.pca_components:
        if "." in args.pca_components:
            pca_components = float(args.pca_components)
        else:
            pca_components = int(args.pca_components)

    manifest = load_manifest(Path(args.manifest))
    labels = manifest["classes"]
    label_map = {label: idx for idx, label in enumerate(labels)}
    device = torch.device(args.device if not args.device.startswith("cuda") or torch.cuda.is_available() else "cpu")
    embedder = build_embedder(args, device)
    identity_slug = embedder.identity.replace("/", "__").replace(":", "_")
    cache_dir = Path(args.embedding_cache) / identity_slug

    datasets = {}
    for split in SPLITS:
        print(f"Building source dataset: {split}", flush=True)
        datasets[split] = source_dataset(
            manifest,
            split,
            label_map,
            embedder,
            cache_dir,
            args.sr,
            args.duration,
            args.batch_size,
            args.aggregate_functions,
        )
        print(f"  {split}: {datasets[split][0].shape[0]} sources, feature_dim={datasets[split][0].shape[1]}", flush=True)

    model_root = Path(args.model_root)
    model_root.mkdir(parents=True, exist_ok=True)
    (model_root / "feature_config.json").write_text(
        json.dumps(
            {
                "manifest": args.manifest,
                "branch": args.branch,
                "ssl_model": args.ssl_model if args.branch == "ssl" else None,
                "pooling": args.pooling if args.branch == "ssl" else None,
                "ecapa_model": args.ecapa_model if args.branch == "ecapa" else None,
                "aggregate_functions": args.aggregate_functions,
                "pca_components": pca_components,
                "sr": args.sr,
                "duration": args.duration,
                "classes": labels,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    summary: dict[str, Any] = {}
    X_train, y_train, _ = datasets["train"]
    for clf_name in args.classifiers:
        print(f"Training classifier: {clf_name}", flush=True)
        clf_root = model_root / clf_name
        clf_root.mkdir(parents=True, exist_ok=True)
        clf = classifier(clf_name, pca_components=pca_components)
        clf.fit(X_train, y_train)
        joblib.dump(clf, clf_root / "classifier.joblib")
        report = {"classes": labels, "branch": args.branch, "classifier": clf_name, "splits": {}}
        for split in SPLITS:
            X, y, rows = datasets[split]
            probs = aligned_probabilities(clf, X, len(labels))
            report["splits"][split] = metric_block(y, probs, labels)
            write_probability_csv(clf_root / f"source_probabilities_{split}.csv", rows, y, probs, labels)
            np.savetxt(
                clf_root / f"source_confusion_matrix_{split}.csv",
                np.array(report["splits"][split]["confusion_matrix"], dtype=int),
                fmt="%d",
                delimiter=",",
            )
        (clf_root / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        summary[clf_name] = {
            split: {
                key: report["splits"][split][key]
                for key in ("accuracy", "macro_f1", "balanced_accuracy")
            }
            for split in SPLITS
        }
    (model_root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
