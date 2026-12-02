import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.parquet as pq
import scipy
import sklearn
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC

WORD = dict(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
CHAR = dict(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
SVC = dict(C=1.0, random_state=42, max_iter=5000, dual=True)
SPLIT = dict(n_splits=5, shuffle=True, random_state=42)
TRAIN = ["id", "prompt_id", "text", "model"]
TEST = ["id", "text"]
SUBMISSION = ["id", "model"]


def read_csv(path, columns):
    table = csv.read_csv(
        path,
        parse_options=csv.ParseOptions(newlines_in_values=True),
        convert_options=csv.ConvertOptions(column_types={c: pa.string() for c in columns}),
    )
    if table.column_names != columns or not table.num_rows:
        raise ValueError(f"Unexpected columns or empty file: {path}")
    data = table.to_pydict()
    if any(not value or not value.strip() for values in data.values() for value in values):
        raise ValueError(f"Empty value in {path}")
    if len(set(data["id"])) != table.num_rows:
        raise ValueError(f"Repeated IDs in {path}")
    return data


def fit(text, labels):
    vectorizers = [TfidfVectorizer(dtype=np.float32, **config) for config in (WORD, CHAR)]
    features = hstack([v.fit_transform(text) for v in vectorizers], format="csr")
    return vectorizers, LinearSVC(**SVC).fit(features, labels)


def predict(fitted, text):
    vectorizers, classifier = fitted
    features = hstack([v.transform(text) for v in vectorizers], format="csr")
    return classifier.predict(features)


def verify_submission(path, ids, labels):
    table = pq.read_table(path)
    if table.column_names != SUBMISSION or table["id"].to_pylist() != list(ids):
        raise ValueError("Submission columns or ID order do not match")
    if not set(table["model"].to_pylist()) <= set(labels):
        raise ValueError("Submission contains a null or illegal label")


def kaggle_data():
    root = Path("/kaggle/input")
    canonical = root / "competitions/name-that-llm"
    if (canonical / "train.csv").is_file() and (canonical / "test.csv").is_file():
        return canonical
    matches = sorted({p.parent for p in root.rglob("train.csv")
                      if "name-that-llm" in p.parts and (p.parent / "test.csv").is_file()})
    if len(matches) != 1:
        raise RuntimeError(f"Expected one competition input directory, found {matches}")
    return matches[0]


def run(data, output, preview=False):
    start = time.perf_counter()
    if any((output / name).exists() for name in ("submission.parquet", "metrics.json")):
        raise FileExistsError(f"Output files already exist in {output}")
    train = read_csv(data / "train.csv", TRAIN)
    test = read_csv(data / "test.csv", TEST)
    text, y, groups = (np.array(train[key]) for key in ("text", "model", "prompt_id"))
    labels = sorted(set(y))
    if len(y) != 2699 or len(set(groups)) != 150 or len(labels) != 18:
        raise ValueError("Unexpected official training data counts")
    if set(train["id"]) & set(test["id"]):
        raise ValueError("Train and test IDs overlap")
    if preview:
        verify_submission(data / "sample_submission.parquet", test["id"], labels)

    train_idx, valid_idx = next(StratifiedGroupKFold(**SPLIT).split(text, y, groups))
    if set(groups[train_idx]) & set(groups[valid_idx]):
        raise RuntimeError("Prompt groups overlap")
    for name, indices in (("training", train_idx), ("validation", valid_idx)):
        missing = sorted(set(labels) - set(y[indices]))
        if missing:
            raise ValueError(f"Fixed first fold is missing labels in {name}: {missing}")

    valid_pred = predict(fit(text[train_idx], y[train_idx]), text[valid_idx])
    report = {
        "experiment": "EXP-001",
        "name": "TF-IDF Word+Character LinearSVC",
        "data": {name: hashlib.sha256((data / name).read_bytes()).hexdigest()
                 for name in ("train.csv", "test.csv")},
        "versions": {"sklearn": sklearn.__version__, "scipy": scipy.__version__,
                     "numpy": np.__version__, "pyarrow": pa.__version__},
        "config": {"word": WORD, "char": CHAR, "dtype": "float32", "svc": SVC,
                   "split": {"class": "StratifiedGroupKFold", "group": "prompt_id",
                             "fold": 0, **SPLIT}},
        "training_rows": len(train_idx),
        "validation_rows": len(valid_idx),
        "training_groups": len(set(groups[train_idx])),
        "validation_groups": sorted(set(groups[valid_idx])),
        "balanced_accuracy": balanced_accuracy_score(y[valid_idx], valid_pred),
        "accuracy": accuracy_score(y[valid_idx], valid_pred),
        "labels": labels,
        "classification_report": classification_report(
            y[valid_idx], valid_pred, labels=labels, zero_division=0, output_dict=True
        ),
        "confusion_matrix": confusion_matrix(y[valid_idx], valid_pred, labels=labels).tolist(),
    }

    predictions = predict(fit(text, y), test["text"])
    output.mkdir(parents=True, exist_ok=True)
    submission = output / "submission.parquet"
    pq.write_table(pa.table({"id": test["id"], "model": predictions.tolist()}), submission)
    verify_submission(submission, test["id"], labels)
    report.update(test_rows=len(test["id"]), elapsed_seconds=time.perf_counter() - start)
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Balanced accuracy: {report['balanced_accuracy']:.6f}; accuracy: {report['accuracy']:.6f}")
    print(f"Verified {len(test['id'])} predictions in {submission}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Run EXP-001 on official local data.")
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output, preview=True)


if __name__ == "__main__":
    main()
