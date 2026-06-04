"""Unified, apples-to-apples comparison of the four fraud classifiers.

Each of the per-model notebooks (Naive Bayes, Logistic Regression, KNN, Decision
Tree) does its own preprocessing, but they were not all evaluated on the *same*
train/test split — the tree notebook used an unstratified `random_state=22` split
while the others used a stratified `random_state=42` split. That makes the headline
numbers not strictly comparable.

This script fixes that: it trains all four models, each with its own representative
feature engineering, on **one shared stratified 80/20 split (seed=42)**, and writes:

    output/model_comparison.csv      metrics table (the canonical comparison)
    output/roc_overlay.png           ROC curves for all four models
    output/confusion_matrices.png    confusion-matrix grid
    output/feature_importance.png    decision-tree feature importances

All target encoders and scalers are fit on the training split only (no leakage).

Run from the repo root or the code/ directory:
    python compare_models.py
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, confusion_matrix)

warnings.filterwarnings("ignore")
SEED = 42

# Resolve paths whether run from repo root or code/
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data" / "balanced_data.csv"
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)


# --------------------------------------------------------------------------- #
# Shared feature engineering + one common split
# --------------------------------------------------------------------------- #
def haversine_km(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, [la1, lo1, la2, lo2])
    dla, dlo = la2 - la1, lo2 - lo1
    a = np.sin(dla / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(dlo / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def load_features():
    df = pd.read_csv(DATA)
    df["dob"] = pd.to_numeric(df["dob"].astype(str).str[-4:], errors="coerce")
    tx = pd.to_datetime(df["unix_time"], unit="s", errors="coerce")
    df["hour"] = tx.dt.hour
    df["dow"] = tx.dt.dayofweek
    df["is_night"] = ((df["hour"] < 6) | (df["hour"] >= 18)).astype(int)
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["age"] = (tx.dt.year - df["dob"]).clip(lower=0)
    df["log_amt"] = np.log1p(df["amt"])
    df["distance_km"] = haversine_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"])
    return df


def target_encode(train_series, test_series, y_train, smoothing=10):
    """Smoothed mean target encoding fit on the training split only."""
    prior = y_train.mean()
    stats = y_train.groupby(train_series).agg(["mean", "count"])
    smooth = (stats["mean"] * stats["count"] + prior * smoothing) / (stats["count"] + smoothing)
    return (train_series.map(smooth).fillna(prior).values,
            test_series.map(smooth).fillna(prior).values)


# --------------------------------------------------------------------------- #
# Per-model feature matrices (built on the shared split)
# --------------------------------------------------------------------------- #
def features_naive_bayes(df, tr, te, y):
    """Binned amt/age + low-cardinality categoricals, one-hot encoded."""
    # job -> sector
    from job_categories import assign_category
    jc = df["job"].apply(assign_category)
    base = pd.DataFrame({
        "amt_binned": pd.cut(df["amt"], bins=[0.999, 9.108, 38.9, 75.5, 183.014, 8517.38]),
        "age_binned": pd.cut(df["age"], bins=[7.999, 24.0, 33.0, 42.0, 55.0, 89.0]),
        "category": df["category"], "gender": df["gender"], "job_category": jc,
        "is_night": df["is_night"], "is_weekend": df["is_weekend"], "state": df["state"],
    })
    cols = list(base.columns)
    Xtr = pd.get_dummies(base.loc[tr], columns=cols)
    Xte = pd.get_dummies(base.loc[te], columns=cols).reindex(columns=Xtr.columns, fill_value=0)
    return Xtr.values, Xte.values, MultinomialNB()


def features_logistic(df, tr, te, y):
    """Frequency + train-only target encoding, scaled continuous features."""
    feats = {}
    # global frequency encodings (label-free -> no leakage)
    for col in ["full_name", "zip", "city", "state"]:
        feats[f"{col}_freq"] = df[col].map(df[col].value_counts())
    base = pd.DataFrame(feats, index=df.index)
    base["amt"] = df["amt"]; base["age"] = df["age"]
    base["is_night"] = df["is_night"]; base["is_weekend"] = df["is_weekend"]
    base["gender_M"] = (df["gender"] == "M").astype(int)
    Xtr, Xte = base.loc[tr].copy(), base.loc[te].copy()
    # train-only target encoding of high-cardinality columns
    for col in ["merchant", "category", "job"]:
        a, b = target_encode(df.loc[tr, col], df.loc[te, col], y.loc[tr])
        Xtr[f"{col}_te"] = a; Xte[f"{col}_te"] = b
    # day-of-week one-hot
    dow = pd.get_dummies(df["dow"], prefix="dow")
    Xtr = pd.concat([Xtr, dow.loc[tr]], axis=1)
    Xte = pd.concat([Xte, dow.loc[te].reindex(columns=dow.columns, fill_value=0)], axis=1)
    scaler = StandardScaler().fit(Xtr)
    return scaler.transform(Xtr), scaler.transform(Xte), LogisticRegression(max_iter=2000)


def features_knn(df, tr, te, y):
    """Six diverse, scaled features incl. train-only merchant/city risk scores."""
    Xtr = pd.DataFrame(index=tr); Xte = pd.DataFrame(index=te)
    for col in ["merchant", "city"]:
        # KNN notebook uses plain (unsmoothed) mean target encoding
        a, b = target_encode(df.loc[tr, col], df.loc[te, col], y.loc[tr], smoothing=0)
        Xtr[f"{col}_te"] = a; Xte[f"{col}_te"] = b
    # KNN notebook defines night as a 10pm-6am window (its own choice)
    knn_night = df["hour"].isin([22, 23, 0, 1, 2, 3, 4, 5]).astype(int)
    Xtr["is_night"] = knn_night.loc[tr].values; Xte["is_night"] = knn_night.loc[te].values
    for col in ["city_pop", "log_amt", "distance_km"]:
        Xtr[col] = df.loc[tr, col].values; Xte[col] = df.loc[te, col].values
    scaler = StandardScaler().fit(Xtr)
    return (scaler.transform(Xtr), scaler.transform(Xte),
            KNeighborsClassifier(n_neighbors=7, weights="distance", p=1))


def features_tree(df, tr, te, y):
    """Label-encode high-cardinality cols (fit on train), one-hot the rest."""
    drop = ["trans_num", "cc_num", "full_name", "first", "last", "street", "lat", "long",
            "is_fraud", "hour", "dow", "is_night", "is_weekend", "age", "log_amt", "distance_km"]
    base = df.drop(columns=[c for c in drop if c in df.columns])
    base = pd.get_dummies(base, columns=["job", "category", "gender"], drop_first=True)
    Xtr, Xte = base.loc[tr].copy(), base.loc[te].copy()
    for col in ["merchant", "city", "state", "zip"]:
        le = LabelEncoder().fit(Xtr[col].astype(str))
        mapping = {k: i for i, k in enumerate(le.classes_)}
        Xtr[col] = Xtr[col].astype(str).map(mapping)
        Xte[col] = Xte[col].astype(str).map(mapping).fillna(-1).astype(int)
    return (Xtr, Xte,
            DecisionTreeClassifier(criterion="entropy", max_depth=10, random_state=SEED))


# --------------------------------------------------------------------------- #
# Run all models on the shared split
# --------------------------------------------------------------------------- #
def main():
    df = load_features()
    y = df["is_fraud"]
    idx = df.index
    tr, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)
    print(f"Shared split: {len(tr)} train / {len(te)} test  "
          f"(test fraud rate {y.loc[te].mean():.1%})\n")

    builders = {
        "Naive Bayes": features_naive_bayes,
        "Logistic Regression": features_logistic,
        "KNN (k=7)": features_knn,
        "Decision Tree": features_tree,
    }

    rows, roc_data, cms = [], {}, {}
    for name, build in builders.items():
        Xtr, Xte, model = build(df, tr, te, y)
        model.fit(Xtr, y.loc[tr])
        pred = model.predict(Xte)
        proba = model.predict_proba(Xte)[:, 1]
        yte = y.loc[te]
        rows.append({
            "model": name,
            "accuracy": round(accuracy_score(yte, pred), 4),
            "precision": round(precision_score(yte, pred), 4),
            "recall": round(recall_score(yte, pred), 4),
            "f1": round(f1_score(yte, pred), 4),
            "roc_auc": round(roc_auc_score(yte, proba), 4),
        })
        fpr, tpr, _ = roc_curve(yte, proba)
        roc_data[name] = (fpr, tpr, roc_auc_score(yte, proba))
        cms[name] = confusion_matrix(yte, pred)
        if name == "Decision Tree":
            tree_imp = pd.Series(model.feature_importances_, index=Xtr.columns)

    table = pd.DataFrame(rows).sort_values("recall", ascending=False)
    table.to_csv(OUT / "model_comparison.csv", index=False)
    print(table.to_string(index=False))
    print(f"\nWrote {OUT/'model_comparison.csv'}")

    # ROC overlay
    plt.figure(figsize=(7, 6))
    for name, (fpr, tpr, a) in roc_data.items():
        plt.plot(fpr, tpr, label=f"{name} (AUC={a:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC curves — shared stratified test set"); plt.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(OUT / "roc_overlay.png", dpi=150); plt.close()

    # Confusion matrix grid
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for ax, (name, cm) in zip(axes.ravel(), cms.items()):
        im = ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center",
                    color="white" if v > cm.max() / 2 else "black", fontsize=13)
        ax.set_title(name); ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Non-Fraud", "Fraud"]); ax.set_yticklabels(["Non-Fraud", "Fraud"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    fig.suptitle("Confusion matrices — shared stratified test set", fontsize=14)
    plt.tight_layout(); plt.savefig(OUT / "confusion_matrices.png", dpi=150); plt.close()

    # Tree feature importance
    plt.figure(figsize=(8, 6))
    tree_imp.sort_values().tail(15).plot(kind="barh", color="#4C72B0")
    plt.xlabel("Importance"); plt.title("Decision Tree — top 15 feature importances")
    plt.tight_layout(); plt.savefig(OUT / "feature_importance.png", dpi=150); plt.close()
    print(f"Wrote ROC, confusion-matrix and feature-importance figures to {OUT}/")


if __name__ == "__main__":
    main()
