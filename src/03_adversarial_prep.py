"""
03_adversarial_prep.py
======================
Normalise the merged dataset, split it into train and test, then add
obfuscated ("adversarial") copies of TRAINING attacks only.

Order matters. The split happens before augmentation, so an attack message
and its obfuscated copy can never end up on opposite sides of the split.
See src/adversarial.py for the full rationale.

Inputs
  data/processed/merged_dataset_v2.csv   (from 02_5, with hard negatives)
  or data/processed/merged_dataset.csv   (from 02, if 02_5 was skipped)

Outputs
  data/splits/X_train.pkl, y_train.pkl   clean train + obfuscated train attacks
  data/splits/X_test.pkl,  y_test.pkl    clean held-out test (never augmented)
  data/splits/train.csv, test.csv        same splits as CSV
  data/splits/test_adv.csv               obfuscated test attacks + clean benign
  data/splits/split_report.json          counts, including leak checks
"""

import json
import os
import sys

import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from src.adversarial import normalize_text, split_then_augment  # noqa: E402

PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
SPLITS_DIR = os.path.join(BASE_DIR, "data", "splits")
os.makedirs(SPLITS_DIR, exist_ok=True)


def load_merged() -> pd.DataFrame:
    for name in ("merged_dataset_v2.csv", "merged_dataset.csv"):
        path = os.path.join(PROCESSED_DIR, name)
        if os.path.exists(path):
            print(f"Loading {path}")
            return pd.read_csv(path)
    raise FileNotFoundError(
        "No merged dataset found. Run src/02_preprocess.py "
        "(and optionally src/02_5_merge_hard_negatives.py) first."
    )


def main() -> None:
    print("=" * 60)
    print("ADVERSARIAL PREP — SPLIT FIRST, AUGMENT TRAIN ONLY")
    print("=" * 60)

    print("\nNormalisation check:")
    for raw in [
        "v3r1fy ur acc0unt imm3d1at3ly",
        "urgentverifyaccountnow",
        "accccount suspendd",
        "y0ur p4ssw0rd h45 3xp1r3d",
    ]:
        print(f"  {raw!r:40} -> {normalize_text(raw)!r}")

    df = load_merged()
    print(
        f"\nLoaded {len(df):,} rows | attack={int((df['label'] == 1).sum()):,} "
        f"benign={int((df['label'] == 0).sum()):,}"
    )

    result = split_then_augment(df)
    rep = result.report

    print("\nCleaning")
    print(f"  conflicting texts removed : {rep['conflicting_texts_removed']:,}")
    print(f"  duplicates removed        : {rep['duplicates_removed']:,}")
    print(f"  rows after cleaning       : {rep['rows_after_cleaning']:,}")
    print("\nSplit (80/20, stratified, before augmentation)")
    print(f"  train (clean)             : {rep['train_rows']:,}")
    print(f"  train (+ obfuscated)      : {rep['train_rows_after_augmentation']:,}")
    print(f"  test  (clean)             : {rep['test_rows']:,}")
    print(f"  test_adv                  : {rep['test_adv_rows']:,}")
    print("\nLeak checks")
    print(f"  test texts also in train     : {rep['test_texts_also_in_train']}")
    print(f"  test_adv texts also in train : {rep['test_adv_texts_also_in_train']}")

    if rep["test_texts_also_in_train"] != 0:
        raise RuntimeError("Leak detected: clean test texts appear in training data.")

    train, test, test_adv = result.train, result.test, result.test_adv

    joblib.dump(train["text"], os.path.join(SPLITS_DIR, "X_train.pkl"))
    joblib.dump(train["label"], os.path.join(SPLITS_DIR, "y_train.pkl"))
    joblib.dump(test["text"], os.path.join(SPLITS_DIR, "X_test.pkl"))
    joblib.dump(test["label"], os.path.join(SPLITS_DIR, "y_test.pkl"))

    train.to_csv(os.path.join(SPLITS_DIR, "train.csv"), index=False)
    test.to_csv(os.path.join(SPLITS_DIR, "test.csv"), index=False)
    test_adv.to_csv(os.path.join(SPLITS_DIR, "test_adv.csv"), index=False)
    with open(os.path.join(SPLITS_DIR, "split_report.json"), "w") as f:
        json.dump(rep, f, indent=2)

    print("\nSaved -> data/splits/ (pkl + csv + split_report.json)")
    print("Next -> src/04_feature_extraction.py")


if __name__ == "__main__":
    main()
