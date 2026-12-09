# Credit Risk Classifier

Predicts whether a loan applicant is a good or bad credit risk on the German Credit dataset, and serves the model in a small Streamlit app. It started as a university course project (Knowledge-Based Systems, Sofia University) and I reworked the evaluation to follow standard credit-risk practice. A Bulgarian version of the original write-up is in [README.bg.md](README.bg.md).

**At a glance**
- Hold-out ROC-AUC **0.77** (Gini 0.54, KS 0.40) against 0.50 for a dummy baseline.
- Leakage-safe workflow: stratified split, cross-validation on the training part only, test set used once.
- One sklearn pipeline holds the preprocessing and model, so training and the app can't drift apart.
- Decision threshold tuned for F2 (catch bad borrowers), with calibration, feature importance and a group-wise fairness check.
- Python, scikit-learn, XGBoost, Streamlit, pytest.

![ROC and precision-recall curves on the hold-out set](reports/roc_pr.png)

## The data

The [German Credit dataset](https://www.kaggle.com/datasets/kabure/german-credit-data-with-risk) has 1,000 loan applicants with age, sex, job level, housing, savings and checking account status, credit amount, loan duration and purpose. Each one is labelled good or bad risk. It's imbalanced: 700 good and 300 bad.

## Method

1. **Split.** A stratified 80/20 split. The 200-row test set is used once, at the end.
2. **Compare.** Four models (logistic regression, decision tree, random forest, XGBoost) plus a dummy baseline, evaluated with 5-fold cross-validation repeated 3 times on the training part only. Class imbalance is handled with class weights.
3. **Select.** The model with the best cross-validated ROC-AUC is chosen. ROC-AUC doesn't depend on a threshold, so the choice isn't tied to F1 or F2.
4. **Threshold.** The decision threshold is tuned to maximise F2 on out-of-fold training scores. F2 values catching bad borrowers more than avoiding false alarms.
5. **Test.** One evaluation on the hold-out set, with ROC-AUC, PR-AUC, KS, Gini, a confusion matrix and calibration.
6. **Deploy.** The chosen recipe is refit on all 1,000 rows and saved as one sklearn pipeline (`models/credit_pipeline.pkl`) that includes the preprocessing, so `app.py` just passes raw values.

Categorical features are one-hot encoded (the old version used arbitrary integer codes, which misleads linear models).

## Results

Cross-validation on the training set, mean over 15 folds (std is about 0.04 for ROC-AUC):

| Model | ROC-AUC | PR-AUC | KS | F1 @0.5 | F2 @0.5 |
| --- | --- | --- | --- | --- | --- |
| Dummy (prior) | 0.500 | 0.300 | 0.000 | 0.000 | 0.000 |
| Logistic regression | 0.747 | 0.561 | 0.427 | 0.568 | 0.643 |
| Decision tree | 0.705 | 0.488 | 0.359 | 0.534 | 0.605 |
| Random forest | 0.760 | 0.568 | 0.459 | 0.585 | 0.640 |
| XGBoost | 0.763 | 0.583 | 0.463 | 0.586 | 0.627 |

XGBoost is selected, but its margin over random forest and logistic regression is well within one standard deviation, so don't read it as a clear win.

Hold-out test set (200 rows, 60 bad), XGBoost:

| Threshold | ROC-AUC | Gini | KS | PR-AUC | Recall (bad) | Precision (bad) | F2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.27 (tuned for F2) | 0.768 | 0.536 | 0.405 | 0.632 | 0.87 | 0.41 | 0.71 |
| 0.50 | 0.768 | 0.536 | 0.405 | 0.632 | 0.63 | 0.49 | 0.60 |

At the tuned threshold the model catches 52 of 60 bad applicants but also flags 74 of 140 good ones. That is the trade-off F2 asks for. With only 200 test rows, these numbers have wide error bars.

Calibration and permutation-importance plots and the full numbers are in `reports/`.

![Permutation importance](reports/importance.png)

**What drives the model:** the checking account status is by far the most important feature, followed by loan duration and credit amount. Sex and housing contribute nothing.

**Fairness check (test set, small groups):** the model flags a higher share of women (74%) than men (58%) and of applicants aged 25 or under (80%) than those over 40 (55%). The groups also differ in actual bad rate, and the groups have only 44 to 139 rows each, so this is a warning sign to look at, not a conclusion.

## Try the app

Python 3.11 or newer.

```bash
pip install -r requirements.txt
streamlit run app.py
```

![Streamlit app showing a prediction](docs/app.png)

The page is in Bulgarian. It shows a good/bad verdict, the risk score, and the threshold. The score is a risk ranking, not a calibrated probability: class weighting pushes the scores up.

The pickle is tied to the library versions in `requirements.txt`, which are pinned. Only load model files you trust, because pickles can run code on load.

## Retraining and tests

```bash
python training/train.py            # retrain, writes models/ and reports/
pip install -r requirements-dev.txt
pytest
```

`training/analysis_model.ipynb` shows the EDA and the results. Run it from inside `training/`.

## Layout

```
app.py                         Streamlit app
credit_risk.py                 Data loading, pipelines, metrics (shared by train and app)
training/train.py              Training and evaluation script
training/analysis_model.ipynb  EDA and results
data/german_credit_data.csv    The dataset
models/                        Saved pipeline and threshold
reports/                       Metrics JSON and plots
tests/                         pytest tests
```

## Limitations

- The dataset is small and old, and it includes attributes like sex and age. A real lender couldn't use a model like this as it is.
- The test set has only 60 bad cases, so test metrics are noisy.
- The score isn't calibrated, and the F2 threshold produces many false alarms.
- No hyperparameter search was run; the settings are reasonable defaults.
