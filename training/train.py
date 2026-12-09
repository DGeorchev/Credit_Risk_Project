"""Train, evaluate and save the credit risk model.

Run from anywhere:  python training/train.py

Protocol
1. Stratified 80/20 split. The test set is touched exactly once, at the end.
2. Repeated stratified CV on the training part compares all candidates
   (and a dummy baseline) on threshold-free metrics.
3. The best model by CV ROC-AUC is chosen; the decision threshold is tuned for F2
   on its out-of-fold scores (training data only).
4. One evaluation on the hold-out test set, plus calibration, permutation
   importance and a group-wise fairness check.
5. The chosen model is refit on all data for the saved artifact.
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import (average_precision_score, brier_score_loss,  # noqa: E402
                             fbeta_score, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import credit_risk as cr  # noqa: E402

REPORTS = cr.ROOT / "reports"


def cross_validate_models(models, X, y, cv):
    """Per-fold metrics plus out-of-fold scores (averaged over repeats)."""
    rows = {n: [] for n in models}
    oof_sum = {n: np.zeros(len(y)) for n in models}
    oof_cnt = np.zeros(len(y))
    for train_idx, val_idx in cv.split(X, y):
        oof_cnt[val_idx] += 1
        Xt, Xv, yt, yv = X.iloc[train_idx], X.iloc[val_idx], y.iloc[train_idx], y.iloc[val_idx]
        for name, model in models.items():
            s = clone(model).fit(Xt, yt).predict_proba(Xv)[:, 1]
            oof_sum[name][val_idx] += s
            pred = s >= 0.5
            rows[name].append({
                "roc_auc": roc_auc_score(yv, s),
                "pr_auc": average_precision_score(yv, s),
                "ks": cr.ks_statistic(yv, s),
                "f1@0.5": fbeta_score(yv, pred, beta=1),
                "f2@0.5": fbeta_score(yv, pred, beta=2),
            })
    summary = {n: pd.DataFrame(r).agg(["mean", "std"]).round(4) for n, r in rows.items()}
    oof = {n: v / oof_cnt for n, v in oof_sum.items()}
    return summary, oof


def fairness_table(X_test, y_test, scores, threshold):
    groups = {
        "Sex": X_test["Sex"],
        "Age group": pd.cut(X_test["Age"], [0, 25, 40, 200], labels=["<=25", "26-40", ">40"]),
    }
    out = []
    for gname, g in groups.items():
        for level in pd.unique(g.dropna()):
            m = (g == level).to_numpy()
            yt, flag = y_test.to_numpy()[m], scores[m] >= threshold
            out.append({
                "attribute": gname, "group": str(level), "n": int(m.sum()),
                "actual_bad_rate": round(float(yt.mean()), 3),
                "flagged_rate": round(float(flag.mean()), 3),
                "recall_bad": round(float(flag[yt == 1].mean()), 3) if (yt == 1).any() else None,
            })
    return out


def make_plots(test_y, test_scores, importance, name):
    REPORTS.mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    fpr, tpr, _ = roc_curve(test_y, test_scores)
    ax[0].plot(fpr, tpr)
    ax[0].plot([0, 1], [0, 1], "--", color="grey")
    ax[0].set(title=f"ROC - {name} (test)", xlabel="False positive rate", ylabel="True positive rate")
    p, r, _ = precision_recall_curve(test_y, test_scores)
    ax[1].plot(r, p)
    ax[1].axhline(test_y.mean(), ls="--", color="grey")
    ax[1].set(title="Precision-recall (test)", xlabel="Recall", ylabel="Precision")
    fig.tight_layout()
    fig.savefig(REPORTS / "roc_pr.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    frac, mean = calibration_curve(test_y, test_scores, n_bins=6, strategy="quantile")
    ax.plot(mean, frac, "o-")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set(title="Calibration (test)", xlabel="Mean predicted score", ylabel="Observed bad rate")
    fig.tight_layout()
    fig.savefig(REPORTS / "calibration.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    imp = importance.sort_values()
    ax.barh(imp.index, imp.values)
    ax.set(title="Permutation importance (drop in test ROC-AUC)")
    fig.tight_layout()
    fig.savefig(REPORTS / "importance.png", dpi=120)
    plt.close(fig)


def main():
    X, y = cr.load_data()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=cr.RANDOM_STATE)
    print(f"train={len(X_tr)} test={len(X_te)} bad rate={y.mean():.2%}")

    pos_weight = float((y_tr == 0).sum() / (y_tr == 1).sum())
    models = cr.make_models(pos_weight)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=cr.RANDOM_STATE)
    summary, oof = cross_validate_models(models, X_tr, y_tr, cv)

    print("\nCross-validation on the training set (mean / std over 15 folds)")
    for n, s in summary.items():
        print(f"\n{n}\n{s.to_string()}")

    candidates = {n: s.loc["mean", "roc_auc"] for n, s in summary.items() if not n.startswith("Dummy")}
    best = max(candidates, key=candidates.get)
    threshold = cr.best_f2_threshold(y_tr, oof[best])
    print(f"\nSelected by CV ROC-AUC: {best} (F2-optimal threshold on OOF scores = {threshold:.2f})")

    model = clone(models[best]).fit(X_tr, y_tr)
    scores = model.predict_proba(X_te)[:, 1]
    test = {
        "at_tuned_threshold": cr.evaluate(y_te, scores, threshold),
        "at_0.5": cr.evaluate(y_te, scores, 0.5),
        "brier": round(float(brier_score_loss(y_te, scores)), 4),
    }
    print("\nHold-out test set:", json.dumps(test, indent=2))

    imp = permutation_importance(model, X_te, y_te, scoring="roc_auc", n_repeats=20,
                                 random_state=cr.RANDOM_STATE)
    importance = pd.Series(imp.importances_mean, index=X_te.columns)
    fairness = fairness_table(X_te, y_te, scores, threshold)
    make_plots(y_te, scores, importance, best)

    REPORTS.mkdir(exist_ok=True)
    report = {
        "selected_model": best,
        "cv_summary": {n: s.to_dict() for n, s in summary.items()},
        "test": test,
        "permutation_importance": importance.round(4).sort_values(ascending=False).to_dict(),
        "fairness_on_test": fairness,
    }
    (REPORTS / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf8")

    # Deployment artifact: same recipe, refit on all data.
    final = clone(models[best]).fit(X, y)
    cr.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(final, cr.MODEL_PATH)
    cr.META_PATH.write_text(json.dumps({
        "model": best, "threshold": threshold, "features": cr.FEATURES,
        "test_roc_auc": test["at_tuned_threshold"]["roc_auc"],
    }, indent=2), encoding="utf8")
    print(f"\nSaved {cr.MODEL_PATH.name}, {cr.META_PATH.name} and reports/")


if __name__ == "__main__":
    main()
