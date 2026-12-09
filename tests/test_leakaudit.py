import numpy as np
import pandas as pd
import pytest

from leakaudit import audit, leakage_rate, leak_free_split, assert_no_leakage


def _toy(seed=0):
    rng = np.random.RandomState(seed)
    rows = []
    for lid in range(200):
        for j in range(rng.randint(1, 4)):
            rows.append({"image_id": f"L{lid}_{j}", "lesion_id": f"L{lid}",
                         "cls": rng.choice(["a", "b", "c"])})
    return pd.DataFrame(rows)


def test_leak_free_split_has_zero_overlap():
    df = leak_free_split(_toy(), group="lesion_id", label="cls", seed=1)
    # every lesion sits in exactly one partition
    assert (df.groupby("lesion_id")["split"].nunique() == 1).all()
    assert set(df["split"]) == {"train", "val", "test"}
    assert leakage_rate(df, group="lesion_id") == 0.0
    assert_no_leakage(df, group="lesion_id")  # must not raise


def test_audit_detects_naive_leakage():
    df = _toy()
    rng = np.random.RandomState(2)
    df["split"] = rng.choice(["train", "test"], size=len(df))
    rep = audit(df, group="lesion_id", split="split")
    assert rep.leakage_rate > 0.0          # naive split leaks
    assert rep.is_leak_free is False
    with pytest.raises(AssertionError):
        assert_no_leakage(df, group="lesion_id")


def test_split_without_label_works():
    df = leak_free_split(_toy(), group="lesion_id", label=None, seed=3)
    assert leakage_rate(df, group="lesion_id") == 0.0


def test_ratios_must_sum_to_one():
    with pytest.raises(ValueError):
        leak_free_split(_toy(), group="lesion_id", ratios=(0.6, 0.2, 0.3))


def test_stratified_split_is_two_stage_and_stratified():
    df = _toy(5)
    out = leak_free_split(df, group="lesion_id", label="cls", seed=7)
    frac = out["split"].value_counts(normalize=True)
    # equal-sized folds: test ~1/7, val ~1/7 of total (6 folds of the remaining 6/7)
    assert abs(frac["test"] - 1 / 7) < 0.05
    assert abs(frac["val"] - 1 / 7) < 0.05
    # class proportions roughly preserved in each partition
    overall = df["cls"].value_counts(normalize=True)
    for s in ["train", "val", "test"]:
        p = out.loc[out.split == s, "cls"].value_counts(normalize=True)
        assert (abs(p.reindex(overall.index, fill_value=0) - overall) < 0.12).all()


def test_reproduces_paper_split_procedure():
    """Same result as the two explicit StratifiedGroupKFold stages."""
    from sklearn.model_selection import StratifiedGroupKFold
    df = _toy(9).reset_index(drop=True)
    out = leak_free_split(df, group="lesion_id", label="cls", seed=42)
    s1 = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)
    trv, te = next(s1.split(df, df["cls"], df["lesion_id"]))
    d = df.iloc[trv]
    s2 = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=42)
    _, va = next(s2.split(d, d["cls"], d["lesion_id"]))
    assert set(out.index[out.split == "test"]) == set(df.index[te])
    assert set(out.index[out.split == "val"]) == set(d.index[va])
