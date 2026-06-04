# Credit Card Fraud Detection

Comparing four classifiers on the **Sparkov synthetic** credit-card transaction dataset to
predict whether a transaction is fraudulent, and to understand *which signals drive fraud*.

**Team (Group 12):** Minji Kim, Nathan Arimilli, Gabriel Sanders, Franco Salinas, Humphrey Hui
· UT Austin McCombs MSBA · *Course data-science project.*

---

## Problem & motivation

Card fraud is rare but costly. The raw dataset has **555,719 transactions with only ~0.39%
fraud** — a severe class imbalance. We ask two questions:

1. **Which customer/transaction features distinguish fraudulent charges?**
2. **How accurately can we predict fraud**, and what trade-off between catching fraud
   (recall) and avoiding false alarms (precision) does each model strike?

Because the goal is fraud detection, **recall** (the share of real fraud we catch) is the
metric we weight most heavily, followed by precision.

## Data

- Source: Kaggle — *Credit Card Transactions Fraud Detection Dataset* (`kartik2112`), the
  Sparkov simulator. The data is **synthetic** (note the `fraud_`-prefixed merchant names and
  generated customer identities), so it is safe to publish openly.
- The full `fraudTest.csv` (~150 MB) is **not committed**. We work from
  [`data/balanced_data.csv`](data/balanced_data.csv) — a **10,000-row balanced sample**: all
  2,145 fraud rows plus 7,855 randomly sampled non-fraud rows (`random_state=42`).
  [`code/make_balanced.py`](code/make_balanced.py) documents exactly how it is built.
- **Caveat:** the ~21% fraud rate in the sample is *not* real-world prevalence (~0.4%);
  balancing is for training only. Absolute precision/recall would differ on naturally
  imbalanced data.

## Approach

Each transaction is enriched with engineered features — `age`, time-of-day (`is_night`),
`is_weekend`, `log_amt`, customer↔merchant `distance_km`, frequency encodings, and
target/risk encodings of high-cardinality fields (`merchant`, `category`, `job`, `city`).
**All target encoders and scalers are fit on the training split only**, so there is no
train/test leakage. We then train four classifiers and compare them on **one shared
stratified 80/20 split (seed 42)**.

## Results

Headline comparison from [`code/compare_models.py`](code/compare_models.py) — all four
models on the **same** stratified test set (2,000 rows, leakage-free):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Decision Tree** (depth 10) | **0.962** | **0.927** | **0.893** | **0.910** | **0.971** |
| KNN (k=7, distance-weighted) | 0.949 | 0.888 | 0.872 | 0.880 | 0.963 |
| Naive Bayes (Multinomial) | 0.911 | 0.827 | 0.737 | 0.779 | 0.927 |
| Logistic Regression | 0.902 | 0.826 | 0.685 | 0.749 | 0.943 |

![ROC curves](output/roc_overlay.png)

**The decision tree wins on every metric**, including the recall we care about most. It
captures non-linear interactions (e.g. high amount *and* night-time) that the linear and
distance-based models can't. Across all models the dominant signals are consistent:

- **Transaction amount** is by far the strongest predictor (72% of the tree's importance).
- **Night-time** transactions and **risky merchants/categories** raise fraud probability.
- **Gender** is essentially unrelated to fraud (Cramér's V ≈ 0.00).

> The per-model notebooks corroborate these numbers. Naive Bayes and KNN reproduce the table
> exactly. Logistic Regression differs by <0.5 pp (the script uses a simpler target encoder
> than the notebook). The decision-tree notebook reports **96% / 90% / 93%** because it used a
> single *unstratified* `random_state=22` split; on the shared stratified split its recall is
> a more honest **89%**. The standardized comparison above is the apples-to-apples view.

## Repository structure

```
data/    balanced_data.csv              the committed 10k balanced sample
code/    01_eda.ipynb                   exploratory analysis (runs on the sample)
         02_naive_bayes.ipynb           Multinomial Naive Bayes
         03_logistic_regression.ipynb   Logistic Regression (train-only target encoding)
         04_knn.ipynb                   K-Nearest Neighbours
         05_classification_tree.ipynb   Decision Tree (best model)
         compare_models.py              unified, leakage-free comparison + figures
         make_balanced.py               rebuilds balanced_data.csv from the raw download
         job_categories.py              maps 470+ job titles into ~13 sectors
output/  model_comparison.csv, roc_overlay.png, confusion_matrices.png, feature_importance.png
report/  Project_..._.pdf (write-up), Presentation_..._.pptx (slides),
         Data_Science_Project_Requirements.pdf (assignment prompt)
```

## Reproduce

```bash
pip install -r requirements.txt

# Regenerate the comparison table + figures (fast, uses the committed sample):
cd code && python compare_models.py

# Or open the notebooks:
jupyter notebook code/
```

Everything runs from the committed `data/balanced_data.csv`. To rebuild that file from
scratch, download `fraudTest.csv` from Kaggle and run `python code/make_balanced.py`.

## Honest limitations

- **Synthetic data.** Patterns (e.g. fraud clustering in specific towns/jobs) reflect the
  Sparkov simulator, not necessarily real-world behavior.
- **Balanced sample.** Metrics are computed at ~21% fraud, not real-world ~0.4%. In
  production we'd evaluate with **PR-AUC** on naturally imbalanced data and tune the decision
  threshold to the institution's cost of a missed fraud vs. a false alarm.
- **No hyperparameter cross-validation.** Tree depth (10) and k (7) were chosen by a small
  grid on a single split; a full CV sweep would firm up these choices.
- Some engineered features (high-cardinality city/zip risk scores) could **memorize**
  simulator-specific locations; their real-world transferability is unverified.
