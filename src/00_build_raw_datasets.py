"""
00_build_raw_datasets.py
========================
Build SE Shield's raw input files from public datasets.

Sources (all public):
  emails.csv          Enron email corpus (Kaggle, columns: file, message)
  Nazario.csv         Nazario phishing corpus            -> attack
  Nigerian_Fraud.csv  Nigerian advance-fee fraud emails  -> attack
  CEAS_08.csv, Enron.csv, Ling.csv, SpamAssasin.csv
                      ham (label 0) -> benign; spam (label 1) -> spam

The last four come from the Kaggle "Phishing Email Dataset" collection, where
label 1 means spam. Spam is unwanted bulk mail, not social engineering, so it
is kept apart from real attacks and 02_preprocess.py labels it benign. Only
phishing (Nazario) and fraud (Nigerian_Fraud) messages count as attacks.

Note: phishing_email.csv in that collection merges all of these files and
counts spam as an attack, so it is NOT used here.

Outputs (in data/raw/):
  enron.csv       copy of emails.csv                       (message)
  phishing.csv    attacks + benign ham                     (text_combined, label)
  spam_email.csv  spam only                                (subject, body, label)

Usage:
  python src/00_build_raw_datasets.py --source "C:/path/to/Datasets"
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")

ATTACK_FILES = ["Nazario.csv", "Nigerian_Fraud.csv"]
MIXED_FILES = ["CEAS_08.csv", "Enron.csv", "Ling.csv", "SpamAssasin.csv"]


def read_mail_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8", encoding_errors="replace", on_bad_lines="skip")
    missing = {"subject", "body", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"{os.path.basename(path)} is missing columns: {sorted(missing)}")
    df = df[["subject", "body", "label"]].copy()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    df["subject"] = df["subject"].fillna("").astype(str)
    df["body"] = df["body"].fillna("").astype(str)
    return df[df["body"].str.strip().str.len() > 0]


def combine(df: pd.DataFrame) -> pd.Series:
    return (df["subject"] + " " + df["body"]).str.strip()


def build_frames(attack_sources: dict[str, pd.DataFrame], mixed_sources: dict[str, pd.DataFrame]):
    """Return (phishing_df, spam_df, counts). Pure function, used by the tests."""
    counts: dict[str, dict[str, int]] = {}
    attack_parts, benign_parts, spam_parts = [], [], []

    for name, df in attack_sources.items():
        # Phishing / fraud corpora: label-1 rows are attacks; any label-0 rows are benign
        attack_parts.append(pd.DataFrame({"text_combined": combine(df[df["label"] == 1]), "label": 1}))
        benign_parts.append(pd.DataFrame({"text_combined": combine(df[df["label"] == 0]), "label": 0}))
        counts[name] = {"attack": int((df["label"] == 1).sum()), "benign": int((df["label"] == 0).sum())}

    for name, df in mixed_sources.items():
        benign_parts.append(pd.DataFrame({"text_combined": combine(df[df["label"] == 0]), "label": 0}))
        spam = df[df["label"] == 1]
        spam_parts.append(pd.DataFrame({"subject": spam["subject"], "body": spam["body"], "label": 1}))
        counts[name] = {"benign": int((df["label"] == 0).sum()), "spam": int(len(spam))}

    phishing = pd.concat(attack_parts + benign_parts, ignore_index=True)
    phishing = phishing[phishing["text_combined"].str.len() > 0].reset_index(drop=True)
    spam = (
        pd.concat(spam_parts, ignore_index=True)
        if spam_parts
        else pd.DataFrame(columns=["subject", "body", "label"])
    )
    return phishing, spam, counts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="folder containing the downloaded CSV files")
    args = ap.parse_args()

    src = args.source
    needed = ["emails.csv"] + ATTACK_FILES + MIXED_FILES
    missing = [f for f in needed if not os.path.exists(os.path.join(src, f))]
    if missing:
        print(f"Missing in {src}: {', '.join(missing)}")
        return 1

    os.makedirs(RAW_DIR, exist_ok=True)

    print("Reading phishing / fraud corpora...")
    attack_sources = {f: read_mail_csv(os.path.join(src, f)) for f in ATTACK_FILES}
    print("Reading ham / spam corpora...")
    mixed_sources = {f: read_mail_csv(os.path.join(src, f)) for f in MIXED_FILES}

    phishing, spam, counts = build_frames(attack_sources, mixed_sources)

    print("\nRows per source")
    for name, c in counts.items():
        print(f"  {name:<20} " + "  ".join(f"{k}={v:,}" for k, v in c.items()))

    phishing.to_csv(os.path.join(RAW_DIR, "phishing.csv"), index=False)
    spam.to_csv(os.path.join(RAW_DIR, "spam_email.csv"), index=False)
    print(f"\nphishing.csv   : {len(phishing):,} rows "
          f"(attack={int((phishing['label'] == 1).sum()):,}, benign={int((phishing['label'] == 0).sum()):,})")
    print(f"spam_email.csv : {len(spam):,} rows (02_preprocess.py labels these benign)")

    print("\nCopying emails.csv -> data/raw/enron.csv (about 1.4 GB, may take a minute)...")
    shutil.copyfile(os.path.join(src, "emails.csv"), os.path.join(RAW_DIR, "enron.csv"))
    print("Done. Next -> python src/02_preprocess.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
