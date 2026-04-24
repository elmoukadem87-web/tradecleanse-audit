"""
Bonus 2 - Monitoring de Data Drift.

Projet: TradeCleanse - DCLE821
Auteur: Imane EL MOUKADEM
Date: 23/04/2026

Un modèle ML entraîné sur une période passée peut perdre en performance
si la distribution des données évolue (changement de régime de volatilité,
choc de marché, évolution réglementaire).

Méthode:
    - Découpage du dataset en deux fenêtres temporelles de 90 jours
      (début vs fin de la période disponible)
    - Test de Kolmogorov-Smirnov à 2 échantillons (scipy.stats.ks_2samp)
    - Seuil p-value < 0.05 pour déclarer un drift significatif
    - Dashboard 2 colonnes par variable: histogramme densité + ECDF
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp

from config import CLEAN_DATASET, DATA_DIR, OUTPUT_DIR, CHART_COLORS
from utils import setup_logger, divider

warnings.filterwarnings("ignore")
LOG = setup_logger()

OUTPUT_CHART = OUTPUT_DIR / "04_drift_monitor.png"
OUTPUT_CSV = DATA_DIR / "drift_report.csv"

WINDOW_DAYS = 90
P_VALUE_THRESHOLD = 0.05
DRIFT_VARIABLES = ["price", "volatility_30d", "notional_eur"]


def build_windows(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = df.copy()
    work["trade_date"] = pd.to_datetime(work["trade_date"], errors="coerce")
    work = work.dropna(subset=["trade_date"]).sort_values("trade_date")

    date_min = work["trade_date"].min()
    date_max = work["trade_date"].max()
    cut_early = date_min + pd.Timedelta(days=WINDOW_DAYS)
    cut_late = date_max - pd.Timedelta(days=WINDOW_DAYS)

    early = work[work["trade_date"] < cut_early]
    late = work[work["trade_date"] >= cut_late]

    LOG.info(f"Fenêtre early: {date_min.date()} -> {cut_early.date()} ({len(early):,} trades)")
    LOG.info(f"Fenêtre late:  {cut_late.date()} -> {date_max.date()} ({len(late):,} trades)")
    return early, late


def ecdf(series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    xs = np.sort(series.values)
    ys = np.arange(1, len(xs) + 1) / len(xs)
    return xs, ys


def run_drift_tests(early: pd.DataFrame, late: pd.DataFrame) -> pd.DataFrame:
    fig, axes = plt.subplots(
        len(DRIFT_VARIABLES), 2,
        figsize=(14, 4.5 * len(DRIFT_VARIABLES)),
        gridspec_kw={"width_ratios": [1.4, 1]},
        facecolor=CHART_COLORS["bg"],
    )
    results = []

    for i, col in enumerate(DRIFT_VARIABLES):
        ax_hist, ax_cdf = axes[i]
        for ax in (ax_hist, ax_cdf):
            ax.set_facecolor(CHART_COLORS["bg"])
            ax.grid(alpha=0.3, linewidth=0.4)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        if col not in early.columns:
            ax_hist.text(0.5, 0.5, f"{col}\nabsente", ha="center", va="center",
                         transform=ax_hist.transAxes, color="gray", fontsize=11)
            results.append({"variable": col, "ks_stat": None,
                            "p_value": None, "drift": "N/A"})
            continue

        s_early = early[col].dropna()
        s_late = late[col].dropna()

        if len(s_early) < 10 or len(s_late) < 10:
            ax_hist.text(0.5, 0.5, f"{col}\ninsuffisant",
                         ha="center", va="center", transform=ax_hist.transAxes)
            results.append({"variable": col, "ks_stat": None,
                            "p_value": None, "drift": "N/A"})
            continue

        ks_stat, p_val = ks_2samp(s_early, s_late)
        drift = p_val < P_VALUE_THRESHOLD
        flag_color = CHART_COLORS["bad"] if drift else CHART_COLORS["good"]
        label = "DRIFT DETECTE" if drift else "Stable"

        results.append({
            "variable": col,
            "ks_stat": round(float(ks_stat), 4),
            "p_value": round(float(p_val), 6),
            "drift": "OUI" if drift else "NON",
            "n_early": len(s_early),
            "n_late": len(s_late),
        })

        # Histogramme densité sur bins communs [p1, p99]
        all_vals = pd.concat([s_early, s_late])
        p_lo, p_hi = all_vals.quantile(0.01), all_vals.quantile(0.99)
        bins = np.linspace(p_lo, p_hi, 45)

        ax_hist.hist(s_early, bins=bins, density=True, alpha=0.55,
                     color=CHART_COLORS["primary"],
                     label=f"early (n={len(s_early):,})")
        ax_hist.hist(s_late, bins=bins, density=True, alpha=0.55,
                     color=CHART_COLORS["bad"],
                     label=f"late (n={len(s_late):,})")
        ax_hist.set_title(f"{col} - Distribution", fontsize=10, fontweight="bold", pad=6)
        ax_hist.set_ylabel("Densité", fontsize=9)
        ax_hist.set_xlabel(col, fontsize=9)
        ax_hist.legend(fontsize=8, framealpha=0.5)

        ax_hist.text(0.98, 0.95, label,
                     transform=ax_hist.transAxes, ha="right", va="top",
                     fontsize=9, fontweight="bold", color=flag_color,
                     bbox=dict(fc="white", ec=flag_color, lw=1.2, pad=3, alpha=0.9))

        # ECDF - l'écart vertical max = KS statistic
        xe, ye = ecdf(s_early)
        xl, yl = ecdf(s_late)
        ax_cdf.plot(xe, ye, color=CHART_COLORS["primary"], lw=1.8, label="early")
        ax_cdf.plot(xl, yl, color=CHART_COLORS["bad"], lw=1.8, label="late")
        ax_cdf.set_xlim(p_lo, p_hi)
        ax_cdf.set_ylim(0, 1.04)
        ax_cdf.set_title(f"ECDF | KS={ks_stat:.4f} p={p_val:.4f}",
                         fontsize=9, fontweight="bold", color=flag_color, pad=6)
        ax_cdf.set_ylabel("Probabilité cumulée", fontsize=9)
        ax_cdf.set_xlabel(col, fontsize=9)
        ax_cdf.legend(fontsize=8, framealpha=0.5)
        ax_cdf.axhline(0.5, color="gray", lw=0.6, ls="--", alpha=0.4)

    fig.suptitle(
        f"Data Drift Dashboard - Kolmogorov-Smirnov (seuil p<{P_VALUE_THRESHOLD})",
        fontsize=11, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_CHART, dpi=160, bbox_inches="tight", facecolor=CHART_COLORS["bg"])
    plt.close(fig)
    LOG.info(f"Dashboard sauvegardé: {OUTPUT_CHART}")

    return pd.DataFrame(results)


def print_summary(report: pd.DataFrame) -> None:
    LOG.info(divider("Synthèse drift", char="="))
    LOG.info("\n" + report.to_string(index=False))

    n_drifted = int((report["drift"] == "OUI").sum())
    total = int((report["drift"] != "N/A").sum())
    LOG.info(f"Variables en drift: {n_drifted}/{total}")

    if n_drifted > 0:
        drifted = report[report["drift"] == "OUI"]["variable"].tolist()
        LOG.info(f"Variables à surveiller: {drifted}")
        LOG.info("Recommandation: ré-entraîner le modèle sur la période récente.")
    else:
        LOG.info("Aucun drift significatif détecté.")


def main():
    df = pd.read_csv(CLEAN_DATASET, low_memory=False)
    early, late = build_windows(df)
    report = run_drift_tests(early, late)
    print_summary(report)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    LOG.info(f"Export CSV: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
