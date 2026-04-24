"""
Bonus 3 - Impact du nettoyage sur la performance ML.

Projet: TradeCleanse - DCLE821
Auteur: Imane EL MOUKADEM
Date: 23/04/2026

Question métier: le cleansing améliore-t-il concrètement la capacité du
modèle à prédire default_flag ?

Protocole:
    - Entraînement d'un Random Forest sur df_raw et df_clean
      avec exactement les mêmes features (intersection)
    - Train/test split 80/20 stratifié sur la cible
    - Métriques: AUC-ROC, précision, rappel, F1 sur la classe 1
    - Comparaison graphique (courbes ROC superposées)

Les NaN de df_raw sont imputés par médiane au sein de prepare() pour
permettre une comparaison équitable (sinon sklearn refuserait df_raw).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score, roc_curve,
)

from config import RAW_DATASET, CLEAN_DATASET, DATA_DIR, OUTPUT_DIR, CHART_COLORS
from utils import setup_logger, divider

warnings.filterwarnings("ignore")
LOG = setup_logger()

OUTPUT_CHART = OUTPUT_DIR / "04_roc_comparison.png"
OUTPUT_CSV = DATA_DIR / "model_comparison.csv"

FEATURES = [
    "price", "quantity", "bid", "ask", "mid_price",
    "volume_j", "volatility_30d", "country_risk",
]
TARGET = "default_flag"
RF_PARAMS = dict(n_estimators=150, max_depth=6, random_state=7, n_jobs=-1)
TEST_SIZE = 0.20
SPLIT_SEED = 7


def prepare(df: pd.DataFrame, label: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    available = [c for c in FEATURES if c in df.columns]
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        LOG.warning(f"[{label}] features absentes ignorées: {missing}")
    if TARGET not in df.columns:
        raise ValueError(f"[{label}] target absente: {TARGET}")

    sub = df[available + [TARGET]].copy()
    for col in available:
        sub[col] = pd.to_numeric(sub[col], errors="coerce")
    sub[TARGET] = pd.to_numeric(sub[TARGET], errors="coerce")
    sub = sub.dropna(subset=[TARGET])
    sub[TARGET] = sub[TARGET].astype(int)

    # Imputation médiane simple pour permettre la comparaison
    for col in available:
        if sub[col].isna().any():
            sub[col] = sub[col].fillna(sub[col].median())

    X = sub[available].values
    y = sub[TARGET].values
    LOG.info(f"[{label}] {len(sub):,} lignes | target=1 : {y.sum()} ({y.mean()*100:.1f}%)")
    return X, y, available


def train_and_eval(X: np.ndarray, y: np.ndarray, label: str) -> tuple[dict, np.ndarray, np.ndarray]:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SPLIT_SEED,
    )
    clf = RandomForestClassifier(**RF_PARAMS)
    clf.fit(X_train, y_train)

    y_prob = clf.predict_proba(X_test)[:, 1]
    y_pred = clf.predict(X_test)
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    metrics = {
        "dataset": label,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "auc_roc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
    }
    return metrics, fpr, tpr


def plot_roc(metrics_raw: dict, metrics_clean: dict,
             fpr_raw, tpr_raw, fpr_clean, tpr_clean) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr_raw, tpr_raw, color=CHART_COLORS["bad"], lw=2,
            label=f"df_raw   - AUC = {metrics_raw['auc_roc']:.3f}")
    ax.plot(fpr_clean, tpr_clean, color=CHART_COLORS["good"], lw=2,
            label=f"df_clean - AUC = {metrics_clean['auc_roc']:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="aléatoire (AUC=0.5)")
    ax.set_xlabel("Taux faux positifs (FPR)", fontsize=10)
    ax.set_ylabel("Taux vrais positifs (TPR)", fontsize=10)
    ax.set_title(
        "Courbes ROC - df_raw vs df_clean\nRandomForest "
        f"n_estimators={RF_PARAMS['n_estimators']} max_depth={RF_PARAMS['max_depth']}",
        fontsize=10, fontweight="bold",
    )
    ax.legend(fontsize=9, framealpha=0.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_CHART, dpi=150, bbox_inches="tight")
    plt.close(fig)
    LOG.info(f"Graphique ROC sauvegardé: {OUTPUT_CHART}")


def analyze(metrics_raw: dict, metrics_clean: dict) -> None:
    LOG.info(divider("Analyse", char="="))
    delta_auc = metrics_clean["auc_roc"] - metrics_raw["auc_roc"]
    delta_f1 = metrics_clean["f1"] - metrics_raw["f1"]

    LOG.info(f"Delta AUC: {delta_auc:+.4f}")
    LOG.info(f"Delta F1 : {delta_f1:+.4f}")

    if delta_auc > 0:
        LOG.info("Le nettoyage améliore la discrimination du modèle.")
    else:
        LOG.info("Gain marginal ou neutre - voir explications ci-dessous.")

    LOG.info("Explications possibles d'un gain faible:")
    LOG.info("  - default_flag très déséquilibré (classe rare)")
    LOG.info("  - L'imputation médiane dans prepare() efface une partie du bénéfice")
    LOG.info("  - RandomForest est robuste aux outliers - la winsorisation ne change "
             "pas beaucoup la structure")

    LOG.info("Pistes d'amélioration:")
    LOG.info("  - class_weight='balanced' ou SMOTE pour traiter le déséquilibre")
    LOG.info("  - Réintégrer les flags _was_missing et is_anomaly_multivariate comme features")
    LOG.info("  - Pipeline sklearn complet (SimpleImputer + Scaler + RF) pour éviter "
             "la fuite de la médiane")
    LOG.info("  - Tester XGBoost ou LightGBM, typiquement meilleurs sur données financières")


def main():
    df_raw = pd.read_csv(RAW_DATASET, low_memory=False)
    df_clean = pd.read_csv(CLEAN_DATASET, low_memory=False)

    LOG.info(divider("Préparation"))
    X_raw, y_raw, _ = prepare(df_raw, "RAW")
    X_clean, y_clean, _ = prepare(df_clean, "CLEAN")

    LOG.info(divider("Entraînement"))
    metrics_raw, fpr_raw, tpr_raw = train_and_eval(X_raw, y_raw, "RAW")
    metrics_clean, fpr_clean, tpr_clean = train_and_eval(X_clean, y_clean, "CLEAN")

    comparison = pd.DataFrame([metrics_raw, metrics_clean])
    LOG.info(divider("Résultats"))
    LOG.info("\n" + comparison.to_string(index=False))

    plot_roc(metrics_raw, metrics_clean, fpr_raw, tpr_raw, fpr_clean, tpr_clean)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    LOG.info(f"Export CSV: {OUTPUT_CSV}")

    analyze(metrics_raw, metrics_clean)


if __name__ == "__main__":
    main()
