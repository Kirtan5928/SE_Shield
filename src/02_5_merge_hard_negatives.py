"""
02_5_merge_hard_negatives.py
============================
Optional step: add hard negatives (benign messages that look like attacks,
e.g. genuine password-reset notices) to the merged dataset.

Input   data/processed/merged_dataset.csv          (from 02_preprocess.py)
        data_generation/phishing_dataset.csv       (hard negatives, optional)
Output  data/processed/merged_dataset_v2.csv       (read by 03_adversarial_prep.py)

This step runs BEFORE 03, so hard negatives go through the same
normalise -> split -> augment-train-only process as every other message.
If the hard-negatives file is missing, the merged dataset is copied through
unchanged and 03 still works.
"""

import os

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
DATA_GEN_DIR = os.path.join(BASE_DIR, "data_generation")

INPUT_PATH = os.path.join(PROCESSED_DIR, "merged_dataset.csv")
HARD_NEG_PATH = os.path.join(DATA_GEN_DIR, "phishing_dataset.csv")
OUTPUT_PATH = os.path.join(PROCESSED_DIR, "merged_dataset_v2.csv")


def main() -> None:
    print("=" * 60)
    print("STEP 02.5 — MERGING HARD NEGATIVES INTO DATASET")
    print("=" * 60)

    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(f"{INPUT_PATH} not found. Run src/02_preprocess.py first.")

    original = pd.read_csv(INPUT_PATH)
    assert {"text", "label"} <= set(original.columns), "merged_dataset.csv needs text and label"
    print(f"Merged dataset : {len(original):,} rows")

    if os.path.exists(HARD_NEG_PATH):
        hard_neg = pd.read_csv(HARD_NEG_PATH)
        assert {"text", "label"} <= set(hard_neg.columns), "hard negatives need text and label"
        print(f"Hard negatives : {len(hard_neg):,} rows")
        df_new = pd.concat([original, hard_neg[["text", "label"]]], ignore_index=True)
    else:
        print(f"Hard negatives file not found ({HARD_NEG_PATH}) — copying dataset through.")
        df_new = original

    df_new = df_new.sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"\nTotal rows   : {len(df_new):,}")
    print(df_new["label"].value_counts().to_string())
    print(f"Attack ratio : {df_new['label'].mean() * 100:.2f}%")

    df_new.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved → {OUTPUT_PATH}")
    print("Next → src/03_adversarial_prep.py")


if __name__ == "__main__":
    main()
