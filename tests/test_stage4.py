from hashlib import md5, sha256

import numpy as np
import pandas as pd
import pytest

from src.mp301.stage4 import (
    chronological_split,
    meets_promotion_rule,
    population_stability_index,
    verify_dvc_csv,
)


def test_psi_ignores_non_finite_values_and_detects_outside_reference_range():
    reference = pd.Series([*range(10), np.nan, np.inf])
    same = pd.Series([*range(10), np.nan])
    shifted = pd.Series([100] * 10)
    psi, missing = population_stability_index(reference, same)
    assert psi == 0
    assert missing == {"train": 2, "later": 1}
    assert population_stability_index(reference, shifted)[0] > 0


def test_chronological_split_keeps_input_order_for_same_date():
    dates = pd.date_range("2026-07-01", periods=30).repeat(10)
    later = pd.DataFrame({"date": dates[::-1], "record_id": range(300)})
    fit, check = chronological_split(later, "date")
    assert (len(fit), len(check)) == (210, 90)
    assert fit["date"].max() < check["date"].min()
    assert fit["record_id"].iloc[:10].tolist() == list(range(290, 300))
    assert set(fit["record_id"]).isdisjoint(check["record_id"])


def test_promotion_threshold_includes_exactly_twelve_percent():
    assert meets_promotion_rule(10.0, 8.8)
    assert not meets_promotion_rule(10.0, np.nextafter(8.8, np.inf))


def test_dvc_verification_rejects_changed_bytes(tmp_path):
    path = tmp_path / "train.csv"
    original = b"waste_kg\n23\n"
    path.write_bytes(original)
    path.with_suffix(".csv.dvc").write_text(
        f"outs:\n- md5: {md5(original).hexdigest()}\n  size: {len(original)}\n",
        encoding="utf-8",
    )
    assert verify_dvc_csv(path) == sha256(original).hexdigest()
    path.write_bytes(original.replace(b"23", b"24"))
    with pytest.raises(ValueError, match="does not match its DVC pointer"):
        verify_dvc_csv(path)

