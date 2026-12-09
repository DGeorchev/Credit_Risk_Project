import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import credit_risk as cr  # noqa: E402


def test_load_data_shape_and_target():
    X, y = cr.load_data()
    assert list(X.columns) == cr.FEATURES
    assert len(X) == len(y) == 1000
    assert set(y.unique()) == {0, 1}
    assert not X.isna().any().any()


def test_ks_perfect_and_random():
    y = np.array([0, 0, 1, 1])
    assert cr.ks_statistic(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert cr.ks_statistic(y, np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.0)


def test_best_f2_threshold_prefers_recall():
    y = np.array([0, 0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.4, 0.35, 0.9])
    # catching both bad cases needs a threshold <= 0.35
    assert cr.best_f2_threshold(y, s) <= 0.35


def test_every_model_fits_and_predicts_probabilities():
    X, y = cr.load_data()
    for name, model in cr.make_models(pos_weight=2.33).items():
        p = model.fit(X, y).predict_proba(X.head(5))[:, 1]
        assert p.shape == (5,) and ((p >= 0) & (p <= 1)).all(), name


def test_saved_pipeline_scores_raw_row_and_unseen_category():
    if not cr.MODEL_PATH.exists():
        pytest.skip("run training/train.py first")
    model = joblib.load(cr.MODEL_PATH)
    meta = json.loads(cr.META_PATH.read_text(encoding="utf8"))
    row = pd.DataFrame([{"Age": 30, "Sex": "male", "Job": 1, "Housing": "own",
                         "Saving accounts": "little", "Checking account": "Unknown",
                         "Credit amount": 2000, "Duration": 12, "Purpose": "car"}])[cr.FEATURES]
    assert 0 <= model.predict_proba(row)[0, 1] <= 1
    row.loc[0, "Purpose"] = "never-seen"  # must not crash
    assert 0 <= model.predict_proba(row)[0, 1] <= 1
    assert 0 < meta["threshold"] < 1
