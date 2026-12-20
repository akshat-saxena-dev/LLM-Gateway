r"""Train the lightweight TF-IDF + LogisticRegression router classifier.

Usage:
    .\.venv\Scripts\python.exe scripts/train_router.py

Saves artifact to artifacts/router_classifier.joblib (git-ignored) plus
artifacts/router_classifier.meta.json containing sklearn version, SHA-256 of the
training dataset, label list, and confidence threshold.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from gateway.router.classifier_router import numeric_feature_vector
from gateway.router.features import extract_route_features


def train_and_save(
    train_path: Path = Path("evals/datasets/routing_train.jsonl"),
    artifact_path: Path = Path("artifacts/router_classifier.joblib"),
    confidence_threshold: float = 0.60,
) -> dict:
    raw_bytes = train_path.read_bytes()
    dataset_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    texts: list[str] = []
    labels: list[str] = []
    num_rows: list[list[float]] = []

    for line in raw_bytes.decode("utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        text = str(item["text"])
        label = str(item["label"])
        req = extract_route_features(
            {"messages": [{"role": "user", "content": text}]},
            requested_model="auto",
        )
        texts.append(text)
        labels.append(label)
        num_rows.append(numeric_feature_vector(req))

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=3000)
    x_text = vectorizer.fit_transform(texts)
    x_num = csr_matrix(np.asarray(num_rows, dtype=float))
    x_all = hstack([x_text, x_num])

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(x_all, labels)

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "vectorizer": vectorizer,
        "clf": clf,
        "sklearn_version": sklearn.__version__,
        "labels": sorted(set(labels)),
    }
    joblib.dump(bundle, artifact_path)

    meta = {
        "sklearn_version": sklearn.__version__,
        "training_set_sha256": dataset_sha256,
        "training_row_count": len(texts),
        "labels": sorted(set(labels)),
        "confidence_threshold": confidence_threshold,
    }
    meta_path = artifact_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    meta = train_and_save()
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
