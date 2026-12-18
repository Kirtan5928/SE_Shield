"""Dataset assembly (src/00_build_raw_datasets.py): spam is kept apart from attacks."""

import importlib.util
from pathlib import Path

import pandas as pd

spec = importlib.util.spec_from_file_location(
    "build_raw", Path(__file__).resolve().parent.parent / "src" / "00_build_raw_datasets.py"
)
build_raw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_raw)


def frame(rows):
    return pd.DataFrame(rows, columns=["subject", "body", "label"])


def test_only_phishing_and_fraud_become_attacks():
    attack_sources = {
        "Nazario.csv": frame([("Verify account", "click here to verify", 1)]),
        "Nigerian_Fraud.csv": frame([("Urgent", "transfer of funds", 1)]),
    }
    mixed_sources = {
        "SpamAssasin.csv": frame([("Meeting", "see you at 3", 0), ("Cheap pills", "buy now", 1)]),
        "Ling.csv": frame([("Seminar", "linguistics talk", 0), ("Win cash", "free offer", 1)]),
    }
    phishing, spam, counts = build_raw.build_frames(attack_sources, mixed_sources)

    attacks = set(phishing.loc[phishing["label"] == 1, "text_combined"])
    assert attacks == {"Verify account click here to verify", "Urgent transfer of funds"}
    benign = set(phishing.loc[phishing["label"] == 0, "text_combined"])
    assert benign == {"Meeting see you at 3", "Seminar linguistics talk"}
    # spam never appears in the attack file
    assert not any("buy now" in t or "free offer" in t for t in phishing["text_combined"])
    assert list(spam["subject"]) == ["Cheap pills", "Win cash"]
    assert counts["SpamAssasin.csv"] == {"benign": 1, "spam": 1}


def test_read_mail_csv_cleans_labels_and_empty_bodies(tmp_path):
    path = tmp_path / "x.csv"
    pd.DataFrame(
        {"sender": ["a", "b", "c"], "subject": ["s1", None, "s3"],
         "body": ["hello there", "", "text"], "label": [1, 0, "bad"]}
    ).to_csv(path, index=False)
    df = build_raw.read_mail_csv(str(path))
    assert list(df["body"]) == ["hello there"]          # empty body and bad label dropped
    assert df["label"].tolist() == [1]
