"""Tests for Layer 1 normalisation and the leak-free split (src/adversarial.py)."""

import numpy as np
import pandas as pd
import pytest

from src.adversarial import (
    clean_and_dedupe,
    generate_adversarial,
    normalize_text,
    split_then_augment,
)


@pytest.mark.parametrize(
    "raw, expected_words",
    [
        ("v3r1fy ur acc0unt imm3d1at3ly", ["verify", "account", "immediately"]),
        ("y0ur p4ssw0rd h45 3xp1r3d", ["your", "password", "has", "expired"]),
        ("accccount suspendd", ["account", "suspended"]),
    ],
)
def test_normalize_undoes_common_obfuscation(raw, expected_words):
    out = normalize_text(raw).lower().split()
    for word in expected_words:
        assert word in out


def test_normalize_splits_glued_words():
    out = normalize_text("urgentverifyaccountnow").lower()
    assert "verify" in out.split() and "account" in out.split()


def test_normalize_leaves_empty_and_non_string_alone():
    assert normalize_text("") == ""
    assert normalize_text(None) is None


def test_generate_adversarial_is_deterministic_for_a_seed():
    text = "please verify your account password immediately to avoid suspension"
    a = generate_adversarial(text, np.random.default_rng(7))
    b = generate_adversarial(text, np.random.default_rng(7))
    assert a == b


def _toy_dataset(n_per_class: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    attack_words = ["verify", "account", "password", "urgent", "suspended", "click", "login"]
    benign_words = ["meeting", "lunch", "report", "friday", "agenda", "notes", "project"]
    rows = []
    for i in range(n_per_class):
        rows.append({"text": f"msg {i} " + " ".join(rng.choice(attack_words, 8)), "label": 1})
        rows.append({"text": f"note {i} " + " ".join(rng.choice(benign_words, 8)), "label": 0})
    return pd.DataFrame(rows)


def test_clean_and_dedupe_drops_duplicates_and_conflicting_labels():
    df = pd.DataFrame(
        {
            "text": ["same text here", "same text here", "both labels", "both labels", "unique one"],
            "label": [1, 1, 1, 0, 0],
        }
    )
    out, report = clean_and_dedupe(df)
    assert sorted(out["text"]) == ["same text here", "unique one"]
    assert report["conflicting_texts_removed"] == 1


def test_split_has_no_overlap_between_train_and_test():
    res = split_then_augment(_toy_dataset())
    train_texts = set(res.train["text"])
    assert not set(res.test["text"]) & train_texts
    assert res.report["test_texts_also_in_train"] == 0


def test_only_training_attacks_are_augmented():
    res = split_then_augment(_toy_dataset())
    # every training row is either a clean training text or an obfuscated attack
    assert res.report["train_rows_after_augmentation"] > res.report["train_rows"]
    added = res.report["train_rows_after_augmentation"] - res.report["train_rows"]
    n_train_attacks = int((res.train["label"] == 1).sum())
    assert added <= n_train_attacks
    # the clean test set is never augmented
    assert res.report["test_rows"] == len(res.test)


def test_adversarial_test_set_comes_from_test_messages():
    res = split_then_augment(_toy_dataset())
    assert len(res.test_adv) == len(res.test)
    assert set(res.test_adv[res.test_adv["label"] == 0]["text"]) == set(
        res.test[res.test["label"] == 0]["text"]
    )


def test_split_is_stratified():
    res = split_then_augment(_toy_dataset())
    share = res.test["label"].mean()
    assert 0.45 <= share <= 0.55
