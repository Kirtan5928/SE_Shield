"""
src/adversarial.py
==================
Layer 1 text normalisation, adversarial augmentation, and a leak-free
train/test split.

Why this module exists
----------------------
Earlier versions of 03_adversarial_prep.py created obfuscated copies of
every attack message *before* splitting into train and test.  A message and
its obfuscated copy could then land on opposite sides of the split, so the
model was partly tested on messages it had already seen during training.
That inflated the reported accuracy.

`split_then_augment` fixes the order:

  1. normalise every message
  2. drop empty messages and duplicates (after normalisation)
  3. drop texts that appear with both labels
  4. split into train / test  (stratified)
  5. create obfuscated copies from TRAINING attacks only
  6. build a separate adversarial test set from TEST attacks only

The clean test set is never augmented, and no augmented text is derived from
a test message that the model trains on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

try:  # wordninja is optional at import time so the module stays testable
    import wordninja
except ImportError:  # pragma: no cover - exercised only without the package
    wordninja = None

RANDOM_STATE = 42
TEST_SIZE = 0.2

# ── L33t maps ────────────────────────────────────────────────────────────────
REVERSE_LEET = {
    "0": "o", "1": "i", "3": "e",
    "4": "a", "5": "s", "7": "t",
    "@": "a", "$": "s", "!": "i",
}

FORWARD_LEET = {
    "o": "0", "i": "1", "e": "3",
    "a": "4", "s": "5", "t": "7",
}

COMMON_CORRECTIONS = {
    "accccount": "account",
    "acccount": "account",
    "veriffy": "verify",
    "verfy": "verify",
    "verrify": "verify",
    "urgant": "urgent",
    "urrgent": "urgent",
    "suspendd": "suspended",
    "susppended": "suspended",
    "passworrd": "password",
    "passwrod": "password",
    "credentals": "credentials",
    "credentail": "credential",
    "confirmm": "confirm",
    "conffirm": "confirm",
    "immedate": "immediate",
    "immediatly": "immediately",
    "securty": "security",
    "securtiy": "security",
    "updte": "update",
    "updatte": "update",
    "clickk": "click",
    "clikc": "click",
    "loginn": "login",
    "loggn": "login",
}

TRANSLATION_TABLE = str.maketrans(REVERSE_LEET)
LONG_TOKEN_LEN = 15


def normalize_text(text: str) -> str:
    """Undo common obfuscation: l33t characters, glued words and misspellings."""
    if not isinstance(text, str) or not text.strip():
        return text

    # 1. l33t characters -> letters (e.g. "p@ssw0rd" -> "password")
    text = text.translate(TRANSLATION_TABLE)

    # 2. split suspiciously long tokens ("urgentverifyaccountnow")
    split_tokens: list[str] = []
    for token in text.split():
        if len(token) > LONG_TOKEN_LEN and wordninja is not None:
            split_tokens.extend(wordninja.split(token))
        else:
            split_tokens.append(token)

    # 3. dictionary correction of common deliberate misspellings
    corrected = [COMMON_CORRECTIONS.get(t.lower(), t) for t in split_tokens]
    return " ".join(corrected)


def generate_adversarial(text: str, rng: np.random.Generator) -> str:
    """Create an obfuscated copy: random l33t substitutions and glued words."""
    if not isinstance(text, str):
        return text
    words = text.split()
    if not words:
        return text

    leet_mask = rng.random(len(words)) < 0.3
    join_mask = rng.random(len(words)) < 0.15

    new_words = []
    for i, word in enumerate(words):
        if leet_mask[i] and len(word) > 3:
            word = "".join(
                FORWARD_LEET.get(c, c) if rng.random() < 0.4 else c for c in word
            )
        new_words.append(word)

    result = []
    i = 0
    while i < len(new_words):
        if join_mask[i] and i + 1 < len(new_words):
            result.append(new_words[i] + new_words[i + 1])
            i += 2
        else:
            result.append(new_words[i])
            i += 1
    return " ".join(result)


@dataclass
class SplitResult:
    train: pd.DataFrame          # clean train + obfuscated train attacks
    test: pd.DataFrame           # clean held-out test (never augmented)
    test_adv: pd.DataFrame       # obfuscated test attacks + clean test benign
    report: dict                 # counts for logging and the README


def clean_and_dedupe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Normalise, drop empties, duplicates, and texts seen with both labels."""
    out = df[["text", "label"]].copy()
    out = out.dropna(subset=["text", "label"])
    out["label"] = out["label"].astype(int)
    out["text"] = out["text"].astype(str).map(normalize_text)
    out = out[out["text"].str.strip().str.len() > 0]

    before = len(out)
    conflicting = out.groupby("text")["label"].nunique()
    conflicting = set(conflicting[conflicting > 1].index)
    out = out[~out["text"].isin(conflicting)]
    out = out.drop_duplicates(subset=["text"]).reset_index(drop=True)

    report = {
        "rows_in": int(len(df)),
        "conflicting_texts_removed": int(len(conflicting)),
        "duplicates_removed": int(before - len(out)),
        "rows_after_cleaning": int(len(out)),
    }
    return out, report


def split_then_augment(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> SplitResult:
    """Leak-free pipeline: clean -> split -> augment train only."""
    clean, report = clean_and_dedupe(df)

    train, test = train_test_split(
        clean,
        test_size=test_size,
        random_state=random_state,
        stratify=clean["label"],
    )
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)

    # Obfuscated copies of TRAINING attacks only
    rng_train = np.random.default_rng(random_state)
    train_attacks = train[train["label"] == 1].copy()
    train_attacks["text"] = train_attacks["text"].map(
        lambda t: generate_adversarial(t, rng_train)
    )
    # Drop any copy identical to an existing training text (no-op variants)
    train_attacks = train_attacks[~train_attacks["text"].isin(set(train["text"]))]
    train_aug = (
        pd.concat([train, train_attacks], ignore_index=True)
        .drop_duplicates(subset=["text"])
        .sample(frac=1, random_state=random_state)
        .reset_index(drop=True)
    )

    # Separate robustness test: obfuscated TEST attacks + clean TEST benign
    rng_test = np.random.default_rng(random_state + 1)
    test_attacks = test[test["label"] == 1].copy()
    test_attacks["text"] = test_attacks["text"].map(
        lambda t: generate_adversarial(t, rng_test)
    )
    test_adv = (
        pd.concat([test[test["label"] == 0], test_attacks], ignore_index=True)
        .sample(frac=1, random_state=random_state)
        .reset_index(drop=True)
    )

    train_texts = set(train_aug["text"])
    report.update(
        {
            "train_rows": int(len(train)),
            "train_rows_after_augmentation": int(len(train_aug)),
            "test_rows": int(len(test)),
            "test_adv_rows": int(len(test_adv)),
            "test_texts_also_in_train": int(test["text"].isin(train_texts).sum()),
            "test_adv_texts_also_in_train": int(
                test_adv["text"].isin(train_texts).sum()
            ),
        }
    )
    return SplitResult(train=train_aug, test=test, test_adv=test_adv, report=report)
