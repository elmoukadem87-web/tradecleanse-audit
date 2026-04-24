"""
Validation du dataset nettoyé.

Projet: TradeCleanse - DCLE821
Client fictif: QuantAxis Capital
Auteur: Imane EL MOUKADEM
Date: 23/04/2026

14 expectations (tests de qualité) inspirées du framework Great Expectations
mais implémentées en pandas natif pour limiter les dépendances. Chaque
expectation retourne un résultat PASS / FAIL + le nombre de lignes en erreur.

Usage:
    python quality_validation.py
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from config import (
    CLEAN_DATASET, DATA_DIR,
    ALLOWED_ASSETS, INVESTMENT_GRADE,
    PRIVATE_FIELDS, DATE_COLUMNS,
)
from utils import setup_logger, divider

warnings.filterwarnings("ignore")
LOG = setup_logger()

REPORT_PATH = DATA_DIR / "ge_validation_report.csv"


@dataclass
class ExpectationResult:
    test_id: int
    name: str
    status: str
    n_failing: int
    detail: str


class QualityValidator:
    """Exécute 14 expectations et produit un rapport structuré."""

    def __init__(self, dataset_path: Path = CLEAN_DATASET):
        self.dataset_path = dataset_path
        self.df: pd.DataFrame | None = None
        self.results: list[ExpectationResult] = []

    def load(self) -> None:
        self.df = pd.read_csv(self.dataset_path, low_memory=False)
        LOG.info(f"Dataset chargé: {self.df.shape[0]:,} x {self.df.shape[1]}")

        # Pré-check PII
        leaked = [c for c in PRIVATE_FIELDS if c in self.df.columns]
        if leaked:
            raise ValueError(f"PII détectées en clair: {leaked}. Relancer le pipeline.")
        hash_cols = [f"{c}_hash" for c in PRIVATE_FIELDS if f"{c}_hash" in self.df.columns]
        LOG.info(f"Colonnes hachées présentes: {hash_cols}")

        for col in DATE_COLUMNS:
            if col in self.df.columns:
                self.df[col] = pd.to_datetime(self.df[col], errors="coerce")

    # ------------------------------------------------------------
    # Helper - enregistre une expectation
    # ------------------------------------------------------------
    def _record(self, test_id: int, name: str, passed: bool,
                n_failing: int = 0, detail: str = "") -> None:
        status = "PASS" if passed else "FAIL"
        line = f"[{status}] E{test_id:02d} - {name}"
        if not passed:
            line += f"  ({n_failing:,} lignes en erreur)"
        if detail:
            line += f"  {detail}"
        LOG.info(line)
        self.results.append(ExpectationResult(test_id, name, status, n_failing, detail))

    # ------------------------------------------------------------
    # Expectations 1 à 14
    # ------------------------------------------------------------
    def e01_unique_trade_id(self):
        n_dup = int(self.df["trade_id"].duplicated().sum())
        n_uniq = int(self.df["trade_id"].nunique())
        self._record(1, "Unicité de trade_id", n_dup == 0, n_dup,
                     f"{n_uniq:,} valeurs uniques / {len(self.df):,} lignes")

    def e02_mandatory_columns(self):
        mandatory = [
            "trade_id", "counterparty_id_hash", "isin", "trade_date",
            "asset_class", "price", "quantity", "default_flag",
        ]
        present = [c for c in mandatory if c in self.df.columns]
        missing = [c for c in mandatory if c not in self.df.columns]
        n_null = int(self.df[present].isna().sum().sum())
        detail = f"colonnes absentes: {missing}" if missing else f"{len(present)} colonnes vérifiées"
        self._record(2, "Colonnes obligatoires non nulles",
                     n_null == 0 and not missing, n_null, detail)

    def e03_settlement_after_trade(self):
        if not {"trade_date", "settlement_date"} <= set(self.df.columns):
            self._record(3, "settlement_date >= trade_date", False, 0, "colonnes absentes")
            return
        ok = self.df["trade_date"].notna() & self.df["settlement_date"].notna()
        n_bad = int((ok & (self.df["settlement_date"] < self.df["trade_date"])).sum())
        self._record(3, "settlement_date >= trade_date", n_bad == 0, n_bad)

    def e04_bid_strictly_less_ask(self):
        if not {"bid", "ask"} <= set(self.df.columns):
            self._record(4, "bid < ask", False, 0, "colonnes absentes")
            return
        ok = self.df["bid"].notna() & self.df["ask"].notna()
        n_bad = int((ok & (self.df["bid"] >= self.df["ask"])).sum())
        self._record(4, "bid < ask", n_bad == 0, n_bad)

    def e05_price_within_spread(self):
        needed = {"bid", "ask", "price"}
        if not needed <= set(self.df.columns):
            self._record(5, "price dans fourchette [bid*0.995, ask*1.005]",
                         False, 0, "colonnes absentes")
            return
        ok = self.df[list(needed)].notna().all(axis=1)
        bad = ok & (
            (self.df["price"] < self.df["bid"] * 0.995) |
            (self.df["price"] > self.df["ask"] * 1.005)
        )
        n_bad = int(bad.sum())
        self._record(5, "price dans fourchette [bid*0.995, ask*1.005]",
                     n_bad == 0, n_bad)

    def e06_mid_price_consistent(self):
        needed = {"bid", "ask", "mid_price"}
        if not needed <= set(self.df.columns):
            self._record(6, "mid_price coherent avec (bid+ask)/2 +/- 1%",
                         False, 0, "colonnes absentes")
            return
        ok = self.df[list(needed)].notna().all(axis=1)
        theo = (self.df["bid"] + self.df["ask"]) / 2
        rel_err = (self.df["mid_price"] - theo).abs() / theo.replace(0, np.nan)
        n_bad = int((ok & (rel_err > 0.01)).sum())
        self._record(6, "mid_price coherent avec (bid+ask)/2 +/- 1%",
                     n_bad == 0, n_bad)

    def e07_asset_class_in_referential(self):
        if "asset_class" not in self.df.columns:
            self._record(7, "asset_class dans referentiel", False, 0, "colonne absente")
            return
        ok = self.df["asset_class"].notna()
        bad = ok & ~self.df["asset_class"].astype(str).str.lower().isin(ALLOWED_ASSETS)
        cats = sorted(self.df["asset_class"].dropna().unique().tolist())
        self._record(7, "asset_class dans referentiel", int(bad.sum()) == 0,
                     int(bad.sum()), f"catégories: {cats}")

    def e08_no_ig_with_default(self):
        if not {"credit_rating", "default_flag"} <= set(self.df.columns):
            self._record(8, "Rating IG incompatible avec default_flag=1",
                         False, 0, "colonnes absentes")
            return
        ok = self.df["credit_rating"].notna() & self.df["default_flag"].notna()
        is_ig = self.df["credit_rating"].astype(str).str.lower().isin(INVESTMENT_GRADE)
        n_bad = int((ok & is_ig & (self.df["default_flag"] == 1)).sum())
        self._record(8, "Rating IG incompatible avec default_flag=1", n_bad == 0, n_bad)

    def e09_notional_positive(self):
        if "notional_eur" not in self.df.columns:
            self._record(9, "notional_eur > 0", False, 0, "colonne absente")
            return
        n_bad = int((self.df["notional_eur"].notna() & (self.df["notional_eur"] <= 0)).sum())
        min_val = self.df["notional_eur"].min()
        self._record(9, "notional_eur > 0", n_bad == 0, n_bad, f"min={min_val:.2f}")

    def e10_country_risk_in_range(self):
        if "country_risk" not in self.df.columns:
            self._record(10, "country_risk dans [0, 100]", False, 0, "colonne absente")
            return
        ok = self.df["country_risk"].notna()
        n_bad = int((ok & ((self.df["country_risk"] < 0) | (self.df["country_risk"] > 100))).sum())
        self._record(10, "country_risk dans [0, 100]", n_bad == 0, n_bad)

    def e11_isin_format(self):
        if "isin" not in self.df.columns:
            self._record(11, "ISIN conforme ISO 6166", False, 0, "colonne absente")
            return
        ok = self.df["isin"].notna()
        pattern = r"^[A-Z]{2}[A-Z0-9]{10}$"
        n_bad = int((ok & ~self.df["isin"].astype(str).str.match(pattern)).sum())
        self._record(11, "ISIN conforme ISO 6166", n_bad == 0, n_bad)

    def e12_volatility_in_range(self):
        if "volatility_30d" not in self.df.columns:
            self._record(12, "volatility_30d dans [0.1, 200]", False, 0, "colonne absente")
            return
        ok = self.df["volatility_30d"].notna()
        n_bad = int((ok & (
            (self.df["volatility_30d"] < 0.1) | (self.df["volatility_30d"] > 200)
        )).sum())
        self._record(12, "volatility_30d dans [0.1, 200]", n_bad == 0, n_bad)

    def e13_global_completeness(self):
        completeness = 1 - self.df.isna().mean().mean()
        self._record(13, "Complétude globale > 90%", completeness > 0.90,
                     0, f"complétude={completeness * 100:.2f}%")

    def e14_no_clear_pii(self):
        leaked = [c for c in PRIVATE_FIELDS if c in self.df.columns]
        hashed = [f"{c}_hash" for c in PRIVATE_FIELDS if f"{c}_hash" in self.df.columns]
        detail = (f"PII en clair: {leaked}" if leaked
                  else f"colonnes hash: {hashed}")
        self._record(14, "Absence de PII en clair", not leaked, len(leaked), detail)

    # ------------------------------------------------------------
    # Orchestration
    # ------------------------------------------------------------
    def run(self) -> pd.DataFrame:
        LOG.info(divider("Validation - 14 expectations", char="="))

        tests: list[Callable] = [
            self.e01_unique_trade_id,
            self.e02_mandatory_columns,
            self.e03_settlement_after_trade,
            self.e04_bid_strictly_less_ask,
            self.e05_price_within_spread,
            self.e06_mid_price_consistent,
            self.e07_asset_class_in_referential,
            self.e08_no_ig_with_default,
            self.e09_notional_positive,
            self.e10_country_risk_in_range,
            self.e11_isin_format,
            self.e12_volatility_in_range,
            self.e13_global_completeness,
            self.e14_no_clear_pii,
        ]
        for test in tests:
            test()

        df_report = pd.DataFrame([asdict(r) for r in self.results])
        self._print_score(df_report)
        self._export(df_report)
        return df_report

    def _print_score(self, df_report: pd.DataFrame) -> None:
        LOG.info(divider("Score", char="="))
        n_pass = int((df_report["status"] == "PASS").sum())
        n_total = len(df_report)
        LOG.info(f"Score: {n_pass}/{n_total} expectations validées")

        if n_pass == n_total:
            LOG.info("Pipeline validé - dataset prêt pour la modélisation.")
        elif n_pass >= n_total * 0.85:
            LOG.info("Qualité acceptable - investiguer les FAIL avant production.")
        else:
            LOG.info("Pipeline à corriger - trop de FAIL.")

        fails = df_report[df_report["status"] == "FAIL"]
        if not fails.empty:
            LOG.info(divider("Détail des FAIL"))
            for _, row in fails.iterrows():
                LOG.info(f"  E{row['test_id']:02d} - {row['name']}")
                LOG.info(f"    Lignes: {row['n_failing']:,} | {row['detail']}")

    def _export(self, df_report: pd.DataFrame) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df_report.to_csv(REPORT_PATH, index=False, encoding="utf-8-sig")
        LOG.info(f"Rapport exporté: {REPORT_PATH}")


def main():
    validator = QualityValidator()
    validator.load()
    validator.run()
    LOG.info("Validation terminée.")


if __name__ == "__main__":
    main()
