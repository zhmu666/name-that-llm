"""Run EXP-002 ablations on the EXP-001 grouped split."""

import argparse
import csv
import hashlib
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
import sklearn
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from baseline import WORD, CHAR, SVC, SPLIT, TRAIN, TEST, read_csv, verify_submission
from stylometric_features import FEATURE_NAMES, style_matrix


@dataclass(frozen=True)
class Config:
    name: str
    blocks: tuple
    weight: float = 1.0
    c: float = 1.0


WEIGHTS = (0.1, 0.25, 0.5)
BASE = "EXP-002-C"
ABLATIONS = [
    Config("EXP-002-A", ("word",)),
    Config("EXP-002-B", ("char",)),
    Config(BASE, ("word", "char")),
    Config("EXP-002-D", ("style",)),
    *[Config(f"EXP-002-E-w{w:g}", ("word", "char", "style"), w) for w in WEIGHTS],
]


def feature_pairs(train_text, eval_text, train_style, eval_style, blocks):
    pairs = {}
    for name, params in (("word", WORD), ("char", CHAR)):
        if name in blocks:
            vectorizer = TfidfVectorizer(dtype=np.float32, **params)
            pairs[name] = vectorizer.fit_transform(train_text), vectorizer.transform(eval_text)
    if "style" in blocks:
        scaler = StandardScaler()
        pairs["style"] = (
            csr_matrix(scaler.fit_transform(train_style)),
            csr_matrix(scaler.transform(eval_style)),
        )
    return pairs


def combine(pairs, config, index):
    return hstack([
        pairs[name][index] * np.float32(config.weight) if name == "style"
        else pairs[name][index]
        for name in config.blocks
    ], format="csr")


def submit_predictions(data, output, config, preview=False):
    train = read_csv(data / "train.csv", TRAIN)
    test = read_csv(data / "test.csv", TEST)
    labels = set(train["model"])
    if len(train["id"]) != 2699 or len(labels) != 18 or set(train["id"]) & set(test["id"]):
        raise ValueError("Unexpected official data or overlapping IDs")
    if preview:
        verify_submission(data / "sample_submission.parquet", test["id"], labels)
    submission = output / "submission.parquet"
    if submission.exists():
        raise FileExistsError(submission)
    blocks = feature_pairs(train["text"], test["text"], style_matrix(train["text"]),
                           style_matrix(test["text"]), config.blocks)
    model = LinearSVC(**(SVC | {"C": config.c}))
    model.fit(combine(blocks, config, 0), train["model"])
    predicted = model.predict(combine(blocks, config, 1)).tolist()
    output.mkdir(parents=True, exist_ok=True)
    with submission.open("xb") as stream:
        pq.write_table(pa.table({"id": test["id"], "model": predicted}), stream)
    verify_submission(submission, test["id"], labels)
    print(f"Verified {len(predicted)} predictions in {submission}", flush=True)


def evaluate_fold(fold_id, configs, pairs, y, tr, va):
    needed = {block for cfg in configs for block in cfg.blocks}
    prep, blocks = pairs(tr, va, needed)
    results = {}
    for cfg in configs:
        start = time.perf_counter()
        model = LinearSVC(**(SVC | {"C": cfg.c}))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(combine(blocks, cfg, 0), y[tr])
        converged = not any(issubclass(item.category, ConvergenceWarning) for item in caught)
        prediction = model.predict(combine(blocks, cfg, 1))
        elapsed = time.perf_counter() - start + sum(prep[b] for b in cfg.blocks)
        score = balanced_accuracy_score(y[va], prediction)
        style = None
        if "style" in cfg.blocks:
            coefs = model.coef_[:, -len(FEATURE_NAMES):] * cfg.weight
            style = np.sqrt(np.mean(coefs ** 2, axis=0))
        results[cfg.name] = (prediction, score, elapsed, style, converged, int(model.n_iter_))
        print(f"{cfg.name} fold={fold_id} BA={score:.6f} converged={converged}", flush=True)
    return results


def evaluate(configs, pairs, y, folds, labels, output, pool):
    predicted = {cfg.name: np.empty_like(y) for cfg in configs}
    scores = {cfg.name: [] for cfg in configs}
    elapsed = dict.fromkeys(predicted, 0.0)
    importance = {cfg.name: [] for cfg in configs if "style" in cfg.blocks}
    convergence = {cfg.name: [] for cfg in configs}
    futures = [
        pool.submit(evaluate_fold, i, configs, pairs, y, tr, va)
        for i, (tr, va) in enumerate(folds, start=1)
    ]
    for (_, va), future in zip(folds, futures, strict=True):
        for name, (prediction, score, seconds, style, converged, iterations) in future.result().items():
            elapsed[name] += seconds
            predicted[name][va] = prediction
            scores[name].append(score)
            convergence[name].append({"converged": converged, "iterations": iterations})
            if style is not None:
                importance[name].append(style)

    results = {}
    for cfg in configs:
        name = cfg.name
        pred = predicted[name]
        result = {
            "config": vars(cfg),
            "balanced_accuracy": balanced_accuracy_score(y, pred),
            "fold_scores": scores[name],
            "fold_mean": float(np.mean(scores[name])),
            "fold_std": float(np.std(scores[name])),
            "accuracy": accuracy_score(y, pred),
            "elapsed_seconds": elapsed[name],
            "convergence": convergence[name],
            "classification_report": classification_report(y, pred, labels=labels, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
        }
        if name in importance:
            result["style_coefficient_rms"] = dict(zip(
                FEATURE_NAMES, np.mean(importance[name], axis=0).tolist(), strict=True))
        results[name] = result
        save_json(output / f"{name}.json", result)
        write_csv(output / f"{name}-oof.csv", ["id", "fold", "actual", "predicted"],
                  zip(pairs.ids, pairs.fold_ids, y, pred, strict=True))
    return results


class FoldFeatures:
    def __init__(self, text, ids, fold_ids, style):
        self.text, self.ids, self.fold_ids, self.style = text, ids, fold_ids, style

    def __call__(self, tr, va, needed):
        timings, matrices = {}, {}
        for block in sorted(needed):
            start = time.perf_counter()
            matrices.update(feature_pairs(self.text[tr], self.text[va], self.style[tr], self.style[va], {block}))
            timings[block] = time.perf_counter() - start
        return timings, matrices


def save_json(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def write_csv(path, header, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def run(data, output, reference, jobs):
    start = time.perf_counter()
    path = data / "train.csv"
    train = read_csv(path, TRAIN)
    text, y, groups = (np.array(train[key]) for key in ("text", "model", "prompt_id"))
    labels = sorted(set(y))
    if (len(y), len(set(groups)), len(labels)) != (2699, 150, 18):
        raise ValueError("Unexpected training data counts")
    folds = list(StratifiedGroupKFold(**SPLIT).split(text, y, groups))
    assignments = np.zeros(len(y), dtype=int)
    visits = np.zeros(len(y), dtype=int)
    fold_info = []
    for i, (tr, va) in enumerate(folds, start=1):
        tg, vg = set(groups[tr]), set(groups[va])
        if tg & vg or set(y[tr]) != set(labels) or set(y[va]) != set(labels):
            raise ValueError(f"Fold {i} failed group separation or coverage")
        visits[va] += 1
        assignments[va] = i
        fold_info.append(dict(fold=i, train_rows=len(tr), validation_rows=len(va),
                              train_groups=len(tg), validation_groups=sorted(vg),
                              train_classes=len(set(y[tr])), validation_classes=len(set(y[va]))))
    if not (visits == 1).all():
        raise ValueError("Each row must be validated exactly once")
    old = json.loads(reference.read_text(encoding="utf-8"))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != old["data"]["train.csv"] or fold_info[0]["validation_groups"] != old["validation_groups"]:
        raise ValueError("Training data or first fold differs from EXP-001")
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "config.json", dict(
        train_sha256=digest, labels=labels, folds=fold_info, split=SPLIT,
        word=WORD, char=CHAR, svc=SVC, dtype="float32", style_weights=WEIGHTS,
        scaler="StandardScaler fitted inside each training fold", versions={
            "scikit-learn": sklearn.__version__, "scipy": scipy.__version__, "numpy": np.__version__},
        gate={"minimum_oof_gain": 0.005, "minimum_winning_folds": 3, "fold_mean_must_improve": True},
    ))
    write_csv(output / "fold-assignments.csv", ["id", "prompt_id", "fold"],
              zip(train["id"], groups, assignments, strict=True))
    feature_start = time.perf_counter()
    style = style_matrix(text)
    style_time = time.perf_counter() - feature_start
    features = FoldFeatures(text, train["id"], assignments, style)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results = evaluate(ABLATIONS, features, y, folds, labels, output, pool)
    baseline = results[BASE]
    if not np.isclose(baseline["fold_scores"][0], old["balanced_accuracy"], atol=1e-12):
        raise ValueError("EXP-002-C failed EXP-001 first-fold score parity")

    def by_score(result):
        return result["balanced_accuracy"]

    def gain(result):
        return result["balanced_accuracy"] - baseline["balanced_accuracy"]

    def winning_folds(result):
        return int(sum(a > b for a, b in zip(result["fold_scores"], baseline["fold_scores"], strict=True)))

    def eligible(result):
        return (gain(result) >= 0.005 and winning_folds(result) >= 3
                and result["fold_mean"] > baseline["fold_mean"])

    fusion = [r for name, r in results.items() if name.startswith("EXP-002-E-")]
    candidates = [result for result in fusion if eligible(result)]
    selected = max(candidates, key=by_score) if candidates else None
    best = max(results.values(), key=by_score)
    save_json(output / "selection.json", dict(
        best=best["config"], best_gain=gain(best), best_winning_folds=winning_folds(best),
        best_fusion=max(fusion, key=by_score)["config"],
        selected=selected["config"] if selected else None,
        style_extraction_seconds=style_time, wall_seconds=time.perf_counter() - start,
    ))
    write_csv(output / "summary.csv",
              ["experiment", "oof_balanced_accuracy", "accuracy", "fold_mean", "fold_std",
               "fold_1", "fold_2", "fold_3", "fold_4", "fold_5", "oof_gain", "winning_folds", "seconds"],
              ([name, r["balanced_accuracy"], r["accuracy"], r["fold_mean"], r["fold_std"],
                *r["fold_scores"], gain(r), winning_folds(r), r["elapsed_seconds"]]
               for name, r in results.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("experiments/EXP-002"))
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    run(args.data, args.output, Path("experiments/EXP-001/local-kaggle-parity-metrics.json"), args.jobs)


if __name__ == "__main__":
    main()
