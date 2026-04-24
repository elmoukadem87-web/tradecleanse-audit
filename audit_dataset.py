"""
Audit initial et profiling du dataset consolidé.

Projet: TradeCleanse - DCLE821
Client fictif: QuantAxis Capital
Auteur: Imane EL MOUKADEM
Date: 23/04/2026

Ce script charge le dataset brut, simule la provenance multi-sources
(Murex, Bloomberg, Refinitiv), pseudonymise les PII avant toute analyse
et produit un rapport d'anomalies + 4 graphiques de diagnostic.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from config import (
    RAW_DATASET, OUTPUT_DIR,
    MISSING_MARKERS, COLUMN_TYPES, DATE_COLUMNS,
    MUREX_COLUMNS, BLOOMBERG_COLUMNS, REFINITIV_COLUMNS,
    PRIVATE_FIELDS, ALLOWED_ASSETS, ALLOWED_RATINGS, INVESTMENT_GRADE,
    CHART_COLORS,
)
from utils import setup_logger, hash_private_columns, compute_missing_rates, divider

warnings.filterwarnings("ignore")
LOG = setup_logger()

OUTPUT_IMAGE = OUTPUT_DIR / "01_profiling_report.png"


@dataclass
class Finding:
    """Une anomalie détectée par le profiling."""
    code: str
    category: str
    columns: str
    severity: str
    description: str
    n_rows: int
    pct: float


class DatasetAuditor:
    """
    Pipeline d'audit : chargement, consolidation multi-sources,
    profiling statistique, détection d'anomalies, export visuels.
    """

    SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}

    def __init__(self, path: Path = RAW_DATASET):
        self.path = path
        self.df: pd.DataFrame | None = None
        self.findings: list[Finding] = []

    # ------------------------------------------------------------
    # Étape 1 - Chargement
    # ------------------------------------------------------------
    def load(self) -> pd.DataFrame:
        LOG.info(divider("Chargement du dataset brut"))
        df = pd.read_csv(
            self.path,
            sep=",",
            encoding="latin1",
            na_values=MISSING_MARKERS,
            keep_default_na=True,
            dtype=COLUMN_TYPES,
            decimal=",",
            thousands=".",
            low_memory=False,
        )
        # Parse des dates - format mixte (ISO + FR) géré automatiquement
        for col in DATE_COLUMNS:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], format="mixed", errors="coerce")
        LOG.info(f"Chargé: {df.shape[0]:,} lignes x {df.shape[1]} colonnes")

        # Pseudonymisation immédiate - pas d'exposition des PII en phase d'audit
        df = hash_private_columns(df, columns=PRIVATE_FIELDS)
        LOG.info(f"PII hachées avant profiling: {PRIVATE_FIELDS}")

        self.df = df
        return df

    # ------------------------------------------------------------
    # Étape 2 - Simulation de la consolidation multi-sources
    # ------------------------------------------------------------
    def simulate_sources(self) -> dict[str, pd.DataFrame]:
        LOG.info(divider("Simulation de la consolidation multi-sources"))
        df = self.df
        sources = {}
        mapping = {
            "Murex":     [f"{c}_hash" if c in PRIVATE_FIELDS else c for c in MUREX_COLUMNS],
            "Bloomberg": BLOOMBERG_COLUMNS,
            "Refinitiv": [f"{c}_hash" if c in PRIVATE_FIELDS else c for c in REFINITIV_COLUMNS],
        }
        for name, cols in mapping.items():
            available = [c for c in cols if c in df.columns]
            sub = df[available].copy()
            sub["source"] = name
            sources[name] = sub
            LOG.info(f"  {name}: {len(available)} colonnes")
        return sources

    # ------------------------------------------------------------
    # Étape 3 - Profiling statistique
    # ------------------------------------------------------------
    def profile(self) -> None:
        LOG.info(divider("Profiling"))
        df = self.df
        LOG.info(f"Shape: {df.shape[0]:,} x {df.shape[1]}")

        miss = compute_missing_rates(df)
        LOG.info("Taux de NaN par colonne:\n" + miss.to_string())

        num_cols = df.select_dtypes(include=["number"]).columns.tolist()
        desc = (
            df[num_cols]
            .describe(percentiles=[.01, .05, .25, .5, .75, .95, .99])
            .T
            .assign(
                skew=df[num_cols].skew().round(3),
                kurt=df[num_cols].kurt().round(3),
            )
        )
        LOG.info("Statistiques numériques:\n" + desc.to_string())

        cat_cols = df.select_dtypes(include=["category", "object", "string"]).columns
        for col in cat_cols:
            n_uniq = df[col].nunique(dropna=True)
            n_miss = df[col].isna().sum()
            LOG.info(f"  [{col}] cardinalité={n_uniq} | NaN={n_miss}")

    # ------------------------------------------------------------
    # Étape 4 - Détection d'anomalies
    # ------------------------------------------------------------
    def _add(self, code, category, columns, severity, description, mask):
        n = int(mask.sum())
        pct = round(n / len(self.df) * 100, 2)
        self.findings.append(Finding(code, category, columns, severity, description, n, pct))

    def detect_anomalies(self) -> pd.DataFrame:
        LOG.info(divider("Détection d'anomalies"))
        df = self.df

        # Doublons
        self._add(
            "dup_exact", "duplicate", "all", "high",
            "Lignes intégralement identiques - resoumissions techniques",
            df.duplicated(keep=False),
        )
        self._add(
            "dup_trade_id", "duplicate", "trade_id", "critical",
            "trade_id non unique - clé primaire violée",
            df["trade_id"].duplicated(keep=False),
        )

        # Valeurs manquantes sur colonnes critiques
        mandatory = {
            "trade_id":        ("critical", "Identifiant transaction manquant"),
            "notional_eur":    ("critical", "Exposition inconnue"),
            "price":           ("critical", "Prix d'exécution manquant"),
            "trade_date":      ("high",     "Date d'exécution manquante"),
            "asset_class":     ("high",     "Classe d'actif absente"),
            "credit_rating":   ("high",     "Note de crédit absente"),
        }
        for col, (sev, desc) in mandatory.items():
            if col in df.columns:
                self._add(f"missing_{col}", "missing", col, sev, desc, df[col].isna())

        # Formats
        if "isin" in df.columns:
            mask = df["isin"].notna() & ~df["isin"].str.match(r"^[A-Z]{2}[A-Z0-9]{10}$", na=False)
            self._add("fmt_isin", "format", "isin", "high",
                      "ISIN non conforme ISO 6166", mask)

        if "asset_class" in df.columns:
            mask = df["asset_class"].notna() & ~df["asset_class"].str.lower().isin(ALLOWED_ASSETS)
            self._add("fmt_asset_class", "format", "asset_class", "high",
                      f"Valeur hors référentiel {ALLOWED_ASSETS}", mask)

        if "credit_rating" in df.columns:
            mask = df["credit_rating"].notna() & ~df["credit_rating"].astype("string").str.upper().isin(ALLOWED_RATINGS)
            self._add("fmt_credit_rating", "format", "credit_rating", "high",
                      f"Note hors référentiel {ALLOWED_RATINGS}", mask)

        if "default_flag" in df.columns:
            mask = df["default_flag"].notna() & ~df["default_flag"].isin([0, 1])
            self._add("fmt_default_flag", "format", "default_flag", "high",
                      "Flag binaire corrompu", mask)

        # Incohérences inter-colonnes
        if {"trade_date", "settlement_date"} <= set(df.columns):
            ok = df["trade_date"].notna() & df["settlement_date"].notna()
            mask = ok & (df["settlement_date"] < df["trade_date"])
            self._add("inco_settlement", "inconsistency",
                      "settlement_date/trade_date", "critical",
                      "Règlement antérieur au trade", mask)

        if {"bid", "ask"} <= set(df.columns):
            ok = df["bid"].notna() & df["ask"].notna()
            mask = ok & (df["bid"] >= df["ask"])
            self._add("inco_bid_ask", "inconsistency", "bid/ask", "critical",
                      "Fourchette inversée (bid >= ask)", mask)

        if {"bid", "ask", "mid_price"} <= set(df.columns):
            ok = df[["bid", "ask", "mid_price"]].notna().all(axis=1)
            theo = (df["bid"] + df["ask"]) / 2
            rel = (df["mid_price"] - theo).abs() / theo.replace(0, np.nan)
            self._add("inco_mid_price", "inconsistency",
                      "mid_price/bid/ask", "high",
                      "mid_price incohérent à 0.01% près",
                      ok & (rel > 0.0001))

        if {"bid", "ask", "price"} <= set(df.columns):
            ok = df[["bid", "ask", "price"]].notna().all(axis=1)
            tol = 0.005
            mask = ok & (
                (df["price"] < df["bid"] * (1 - tol)) |
                (df["price"] > df["ask"] * (1 + tol))
            )
            self._add("inco_price_spread", "inconsistency", "price", "high",
                      "price hors fourchette [bid, ask] +/- 0.5%", mask)

        if "notional_eur" in df.columns:
            mask = df["notional_eur"].notna() & (df["notional_eur"] <= 0)
            self._add("inco_notional", "inconsistency", "notional_eur", "critical",
                      "Notionnel <= 0 sans documentation short", mask)

        if "country_risk" in df.columns:
            mask = df["country_risk"].notna() & (
                (df["country_risk"] < 0) | (df["country_risk"] > 100)
            )
            self._add("inco_country_risk", "inconsistency", "country_risk", "medium",
                      "Score pays hors [0, 100]", mask)

        if "volatility_30d" in df.columns:
            mask = df["volatility_30d"].notna() & (
                (df["volatility_30d"] <= 0) | (df["volatility_30d"] > 200)
            )
            self._add("inco_volatility", "inconsistency", "volatility_30d", "high",
                      "Volatilité hors (0, 200]", mask)

        if {"credit_rating", "default_flag"} <= set(df.columns):
            ok = df["credit_rating"].notna() & df["default_flag"].notna()
            mask = (
                ok &
                df["credit_rating"].astype("string").str.upper().isin({"AAA", "AA", "A"}) &
                (df["default_flag"] == 1)
            )
            self._add("inco_rating_default", "inconsistency",
                      "credit_rating/default_flag", "critical",
                      "Émetteur investment-grade en défaut avéré", mask)

        # Outliers statistiques (IQR x 3, seuil élargi pour distributions financières)
        outlier_cols = {
            "notional_eur":   "high",
            "price":          "high",
            "quantity":       "medium",
            "volatility_30d": "high",
            "volume_j":       "low",
            "country_risk":   "low",
        }
        for col, sev in outlier_cols.items():
            if col not in df.columns:
                continue
            s = df[col].dropna()
            if s.empty:
                continue
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            lo, hi = q1 - 3 * iqr, q3 + 3 * iqr
            mask = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
            self._add(f"outlier_{col}", "outlier", col, sev,
                      f"IQRx3 - hors [{lo:.2f}, {hi:.2f}]", mask)

        # Synthèse
        report = pd.DataFrame([f.__dict__ for f in self.findings])
        report["rank"] = report["severity"].map(self.SEVERITY_ORDER)
        report = report.sort_values(["rank", "n_rows"], ascending=[True, False])
        report = report.drop(columns="rank").reset_index(drop=True)

        LOG.info(divider("Rapport d'anomalies"))
        for _, row in report.iterrows():
            LOG.info(
                f"[{row['severity'].upper():<8}] {row['code']:<22} "
                f"{row['n_rows']:>6,} lignes ({row['pct']:>5.1f}%) "
                f"| {row['columns']}"
            )

        critical_rows = report[report["severity"] == "critical"]["n_rows"].sum()
        LOG.info(f"Total règles testées: {len(report)}")
        LOG.info(f"Lignes critiques (cumul): {critical_rows:,}")
        return report

    # ------------------------------------------------------------
    # Étape 5 - Visualisations
    # ------------------------------------------------------------
    def _setup_style(self):
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.size": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.linewidth": 0.35,
            "grid.alpha": 0.5,
            "axes.facecolor": CHART_COLORS["bg"],
            "figure.facecolor": CHART_COLORS["bg"],
            "text.color": CHART_COLORS["text"],
        })

    def _plot_missing_rates(self, ax):
        miss = (
            self.df.isna().mean().mul(100)
            .sort_values(ascending=True)
        )
        colors = [
            CHART_COLORS["bad"] if v > 20
            else CHART_COLORS["warn"] if v > 5
            else CHART_COLORS["good"]
            for v in miss
        ]
        bars = ax.barh(miss.index, miss.values, color=colors,
                       edgecolor="white", linewidth=0.4, height=0.7)
        for bar, v in zip(bars, miss.values):
            if v > 0.05:
                ax.text(v + 0.3, bar.get_y() + bar.get_height() / 2,
                        f"{v:.1f}%", va="center", fontsize=7.5)
        ax.axvline(5, color=CHART_COLORS["warn"], lw=1, ls="--", alpha=0.7, label="seuil 5%")
        ax.axvline(20, color=CHART_COLORS["bad"], lw=1, ls="--", alpha=0.7, label="seuil 20%")
        ax.set_xlabel("% valeurs manquantes")
        ax.set_title("Taux de NaN par colonne", fontweight="bold", pad=8)
        ax.set_xlim(0, max(miss.max() * 1.15, 1))
        ax.legend(fontsize=7.5, framealpha=0.5)
        ax.grid(axis="y", alpha=0)

    def _plot_asset_class(self, ax):
        series = (
            self.df["asset_class"]
            .astype("string").str.strip().str.lower()
            .fillna("[missing]")
        )
        counts = series.value_counts()

        def pick(val):
            if val in ALLOWED_ASSETS: return CHART_COLORS["primary"]
            if val == "[missing]":   return CHART_COLORS["warn"]
            return CHART_COLORS["bad"]

        colors = [pick(v) for v in counts.index]
        bars = ax.bar(range(len(counts)), counts.values,
                      color=colors, edgecolor="white", linewidth=0.4, width=0.65)
        ax.set_xticks(range(len(counts)))
        ax.set_xticklabels(counts.index, rotation=35, ha="right", fontsize=7.5)
        for bar, v in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    v + counts.max() * 0.01, f"{v:,}",
                    ha="center", fontsize=7.5)
        legend = [
            mpatches.Patch(color=CHART_COLORS["primary"], label="valide"),
            mpatches.Patch(color=CHART_COLORS["warn"], label="manquant"),
            mpatches.Patch(color=CHART_COLORS["bad"], label="hors référentiel"),
        ]
        ax.legend(handles=legend, fontsize=7.5, framealpha=0.5)
        ax.set_title("Distribution asset_class (toutes variantes)", fontweight="bold", pad=8)
        ax.set_ylabel("Nb trades")
        ax.grid(axis="x", alpha=0)

    def _plot_bid_ask(self, ax):
        df = self.df
        ok = df["bid"].notna() & df["ask"].notna()
        bid = df.loc[ok, "bid"]
        ask = df.loc[ok, "ask"]
        inverted = bid >= ask
        normal = ~inverted

        SAMPLE = 3000
        idx_n = bid[normal].index
        rng = np.random.default_rng(0)
        if len(idx_n) > SAMPLE:
            idx_n = rng.choice(idx_n, SAMPLE, replace=False)

        ax.scatter(bid.loc[idx_n], ask.loc[idx_n], s=8, alpha=0.35,
                   color=CHART_COLORS["primary"],
                   label=f"normal ({normal.sum():,})", zorder=2)
        ax.scatter(bid[inverted], ask[inverted], s=40, alpha=0.85,
                   color=CHART_COLORS["bad"], marker="X",
                   label=f"bid >= ask ({inverted.sum():,})", zorder=4)

        lims = [min(bid.min(), ask.min()), max(bid.max(), ask.max())]
        ax.plot(lims, lims, color=CHART_COLORS["warn"], lw=1.2, ls="--",
                alpha=0.8, label="bid = ask", zorder=3)
        ax.set_xlabel("bid")
        ax.set_ylabel("ask")
        ax.set_title("Scatter bid vs ask", fontweight="bold", pad=8)
        ax.legend(fontsize=7.5, framealpha=0.5)

    def _plot_settlement_delay(self, ax):
        df = self.df
        for col in DATE_COLUMNS:
            if df[col].dtype == "object" or str(df[col].dtype) == "string":
                df[col] = pd.to_datetime(df[col], format="mixed", errors="coerce")

        ok = df["trade_date"].notna() & df["settlement_date"].notna()
        delay = (
            pd.to_datetime(df.loc[ok, "settlement_date"]) -
            pd.to_datetime(df.loc[ok, "trade_date"])
        ).dt.days

        clipped = delay.clip(-5, 15)
        bins = np.arange(-5.5, 15.5, 1)
        centers = (bins[:-1] + bins[1:]) / 2

        def color_for(c):
            if c < 0: return CHART_COLORS["bad"]
            if c == 0: return CHART_COLORS["warn"]
            if 0 < c <= 5: return CHART_COLORS["good"]
            return CHART_COLORS["warn"]

        colors = [color_for(c) for c in centers]
        counts, _ = np.histogram(clipped, bins=bins)
        ax.bar(centers, counts, width=0.85, color=colors,
               edgecolor="white", linewidth=0.4)

        ax.axvline(2, color=CHART_COLORS["accent"], lw=1.5, label="T+2 standard")
        ax.axvline(0, color=CHART_COLORS["warn"], lw=1, ls="--", alpha=0.7, label="T+0 suspect")
        ax.axvline(5, color=CHART_COLORS["warn"], lw=1, ls="--", alpha=0.7, label="T+5 limite")

        n_neg = int((delay < 0).sum())
        n_late = int((delay > 5).sum())
        ax.text(-4.8, counts.max() * 0.9,
                f"Délai < 0\n{n_neg} lignes", fontsize=7.5,
                color=CHART_COLORS["bad"], ha="left",
                bbox=dict(fc="white", ec=CHART_COLORS["bad"], lw=0.5, pad=2, alpha=0.85))
        ax.text(6.5, counts.max() * 0.9,
                f"Délai > 5\n{n_late} lignes", fontsize=7.5,
                color=CHART_COLORS["warn"], ha="left",
                bbox=dict(fc="white", ec=CHART_COLORS["warn"], lw=0.5, pad=2, alpha=0.85))

        ax.set_xlabel("Délai en jours (settlement - trade)")
        ax.set_ylabel("Nb trades")
        ax.set_title("Délai de règlement", fontweight="bold", pad=8)
        ax.set_xticks(range(-5, 16))
        ax.legend(fontsize=7.5, framealpha=0.5)

    def build_report_chart(self) -> Path:
        LOG.info(divider("Génération du rapport graphique"))
        self._setup_style()
        fig, axes = plt.subplots(2, 2, figsize=(16, 12),
                                 gridspec_kw={"hspace": 0.42, "wspace": 0.32})
        fig.suptitle(
            "TradeCleanse - Rapport de profiling initial",
            fontsize=13, fontweight="bold", y=0.98,
        )
        self._plot_missing_rates(axes[0, 0])
        self._plot_asset_class(axes[0, 1])
        self._plot_bid_ask(axes[1, 0])
        self._plot_settlement_delay(axes[1, 1])

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        plt.savefig(OUTPUT_IMAGE, dpi=170, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        LOG.info(f"Rapport graphique sauvegardé: {OUTPUT_IMAGE}")
        return OUTPUT_IMAGE


def main():
    auditor = DatasetAuditor()
    auditor.load()
    auditor.simulate_sources()
    auditor.profile()
    auditor.detect_anomalies()
    auditor.build_report_chart()
    LOG.info("Audit terminé.")


if __name__ == "__main__":
    main()
