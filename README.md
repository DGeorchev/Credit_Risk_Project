# Credit Risk Classifier

A small machine learning project that predicts whether a loan applicant is a good or bad credit risk, with a Streamlit page where you can type in an applicant and get a prediction. It was a university course project (Knowledge-Based Systems, Sofia University). A Bulgarian version of this write-up is in [README.bg.md](README.bg.md).

## The data

The [German Credit dataset](https://www.kaggle.com/datasets/kabure/german-credit-data-with-risk) has 1,000 loan applicants with age, sex, job level, housing, savings and checking account status, credit amount, loan duration and purpose. Each one is labelled good or bad risk. It's imbalanced: 700 good and 300 bad.

## What I did

I compared four models: logistic regression, a decision tree, a random forest and XGBoost. Because only 30% of applicants are "bad", I used class weighting in every model so they don't just predict "good" for everyone. I evaluated them with 10-fold cross-validation repeated 3 times, and I looked at F1 and F2. F2 weights catching bad borrowers more heavily than avoiding false alarms, which is what a lender would care about.

Results on the "bad" class, mean over the cross-validation runs:

| Model | F1 | F2 |
| --- | --- | --- |
| Logistic regression | 0.499 | 0.557 |
| Decision tree | 0.454 | 0.447 |
| Random forest | 0.484 | 0.425 |
| XGBoost | 0.546 | 0.542 |

The scores aren't high, and the differences between models are within about one standard deviation (around 0.06), so I wouldn't claim any of them is clearly better. I picked XGBoost for the app because it had the best F1 and a competitive F2. This is a small dataset and a hard problem, and the notebook is an honest comparison, not a production credit model.

## Try the app

You need a recent Python 3 (I tested it on 3.14).

```bash
pip install -r requirements.txt
streamlit run app.py
```

Fill in the applicant's details and press the button. The page itself is in Bulgarian: "Добър" means good risk and "Лош" means bad risk.

If you see a scikit-learn version warning when it starts, that's because the saved model was created with an older version. It still works.

## Retraining

The whole workflow, from cleaning the data to saving the model, is in `training/analysis_model.ipynb`. Run it from inside the `training` folder so its relative paths resolve. It writes the model files into `models/`.

## Layout

```
app.py                         Streamlit app
training/analysis_model.ipynb  Data prep, model comparison, final training
data/german_credit_data.csv    The dataset
models/                        Saved XGBoost model and label encoders
```

## Limitations

- There is no separate hold-out test set. The scores come from cross-validation, and the final model is trained on all 1,000 rows.
- The dataset is small and old, and it includes attributes like sex and age. A real lender couldn't use a model like this as it is.
- The app trusts whatever you type in and doesn't explain its predictions.
