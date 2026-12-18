"""
08_evaluate_holdout.py
======================
Reproducible Layer 2 evaluation on the held-out test sets written by
03_adversarial_prep.py. Nothing in these sets was used for training.

Reports, for the SVM gate (stage 1A) and LR risk scorer (stage 1B):
  * test.csv      clean held-out messages
  * test_adv.csv  obfuscated held-out attacks + clean held-out benign,
                  scored twice: as-is, and after Layer 1 normalisation

Metrics: accuracy, precision / recall / F1 for the attack class,
ROC-AUC (from LR probabilities), confusion matrix, per-message latency.

Usage (from the project root):
  python src/08_evaluate_holdout.py
  python src/08_evaluate_holdout.py --models-dir models --output results/holdout_eval.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from src.adversarial import normalize_text  # noqa: E402

SPLITS_DIR = os.path.join(BASE_DIR, "data", "splits")


def score(texts: list[str], y: np.ndarray, tfidf, svm, lr) -> dict:
    latencies = []
    svm_pred = np.empty(len(texts), dtype=int)
    for i, t in enumerate(texts):  # one at a time, like the live service
        t0 = time.perf_counter()
        svm_pred[i] = int(svm.predict(tfidf.transform([t]))[0])
        latencies.append((time.perf_counter() - t0) * 1000)

    lr_prob = lr.predict_proba(tfidf.transform(texts))[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, svm_pred, labels=[0, 1]).ravel()
    lat = np.array(latencies)
    auc = roc_auc_score(y, lr_prob) if len(set(y)) == 2 else None
    return {
        "n": int(len(y)),
        "attack": int(y.sum()),
        "benign": int((y == 0).sum()),
        "svm_gate": {
            "accuracy": round(float(accuracy_score(y, svm_pred)), 4),
            "precision_attack": round(float(precision_score(y, svm_pred, zero_division=0)), 4),
            "recall_attack": round(float(recall_score(y, svm_pred, zero_division=0)), 4),
            "f1_attack": round(float(f1_score(y, svm_pred, zero_division=0)), 4),
            "confusion": {"TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)},
        },
        "lr_risk_scorer": {"roc_auc": round(float(auc), 4) if auc is not None else None},
        "svm_latency_ms": {
            "p50": round(float(np.percentile(lat, 50)), 3),
            "p95": round(float(np.percentile(lat, 95)), 3),
        },
    }


def load_split(name: str) -> pd.DataFrame | None:
    path = os.path.join(SPLITS_DIR, name)
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path).dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(int)
    df["text"] = df["text"].astype(str)
    return df


def print_block(title: str, r: dict) -> None:
    g = r["svm_gate"]
    print(f"\n{title}  (n={r['n']:,}: attack={r['attack']:,} benign={r['benign']:,})")
    print(f"  accuracy   {g['accuracy']:.4f}")
    print(f"  precision  {g['precision_attack']:.4f}   recall {g['recall_attack']:.4f}   "
          f"F1 {g['f1_attack']:.4f}")
    print(f"  ROC-AUC (LR) {r['lr_risk_scorer']['roc_auc']}")
    print(f"  confusion  {g['confusion']}")
    print(f"  SVM latency p50={r['svm_latency_ms']['p50']} ms  p95={r['svm_latency_ms']['p95']} ms")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-dir", default=os.path.join(BASE_DIR, "models"))
    ap.add_argument("--output", default=os.path.join(BASE_DIR, "results", "holdout_eval.json"))
    args = ap.parse_args()

    tfidf = joblib.load(os.path.join(args.models_dir, "tfidf_vectorizer.pkl"))
    svm = joblib.load(os.path.join(args.models_dir, "stage1a_svm_final.pkl"))
    lr = joblib.load(os.path.join(args.models_dir, "stage1b_lr_final.pkl"))

    test = load_split("test.csv")
    if test is None:
        raise FileNotFoundError("data/splits/test.csv not found. Run src/03_adversarial_prep.py first.")

    results: dict = {"test_clean": score(test["text"].tolist(), test["label"].to_numpy(), tfidf, svm, lr)}
    print_block("CLEAN HELD-OUT TEST", results["test_clean"])

    test_adv = load_split("test_adv.csv")
    if test_adv is not None:
        y_adv = test_adv["label"].to_numpy()
        raw = test_adv["text"].tolist()
        results["test_adv_raw"] = score(raw, y_adv, tfidf, svm, lr)
        results["test_adv_normalised"] = score([normalize_text(t) for t in raw], y_adv, tfidf, svm, lr)
        print_block("OBFUSCATED HELD-OUT TEST (as-is)", results["test_adv_raw"])
        print_block("OBFUSCATED HELD-OUT TEST (after Layer 1 normalisation)", results["test_adv_normalised"])

    report_path = os.path.join(SPLITS_DIR, "split_report.json")
    if os.path.exists(report_path):
        with open(report_path) as f:
            results["split_report"] = json.load(f)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved → {args.output}")


if __name__ == "__main__":
    main()
