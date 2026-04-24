"""
Bonus 1 - Détection de Wash Trading.

Projet: TradeCleanse - DCLE821
Auteur: Imane EL MOUKADEM
Date: 23/04/2026

Le wash trading (MAR Article 12) consiste à exécuter plusieurs trades
opposés sur le même instrument pour gonfler artificiellement les volumes.

Critères de suspicion retenus :
    - Même ISIN
    - Même trader (trader_id_hash)
    - Même jour
    - Quantités quasi-identiques (écart < 5%)
    - Prix quasi-identiques (écart < 0.1%)

Ces critères donnent une liste à remonter au compliance officer pour
investigation approfondie (les paires détectées ne sont pas nécessairement
frauduleuses mais doivent être vérifiées).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from config import CLEAN_DATASET, DATA_DIR
from utils import setup_logger, divider

warnings.filterwarnings("ignore")
LOG = setup_logger()

OUTPUT_CSV = DATA_DIR / "wash_trading_suspects.csv"

PRICE_THRESHOLD = 0.1   # %
QTY_THRESHOLD = 5.0     # %
GROUP_KEYS = ["isin", "trader_id_hash", "trade_date"]
REQUIRED_COLS = ["trade_id", "isin", "trader_id_hash",
                 "trade_date", "quantity", "price"]


def detect_wash_trades(df: pd.DataFrame) -> pd.DataFrame:
    """Retourne le DataFrame des paires suspectes."""
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        LOG.warning(f"Colonnes absentes: {missing}")
        return pd.DataFrame()

    work = df[REQUIRED_COLS].dropna().copy()
    work["trade_date"] = pd.to_datetime(work["trade_date"], errors="coerce")
    work = work.dropna(subset=["trade_date"])

    # Self-join sur les clés de groupement
    pairs = work.merge(work, on=GROUP_KEYS, suffixes=("_1", "_2"))

    # Paires distinctes uniquement (trade_id_1 < trade_id_2 évite les miroirs)
    pairs = pairs[pairs["trade_id_1"] < pairs["trade_id_2"]].copy()

    # Écart relatif prix / quantité
    pairs["delta_price_pct"] = (
        (pairs["price_1"] - pairs["price_2"]).abs()
        / pairs[["price_1", "price_2"]].mean(axis=1)
        * 100
    ).round(4)
    pairs["delta_qty_pct"] = (
        (pairs["quantity_1"] - pairs["quantity_2"]).abs()
        / pairs[["quantity_1", "quantity_2"]].mean(axis=1)
        * 100
    ).round(4)

    suspects_mask = (
        (pairs["delta_price_pct"] < PRICE_THRESHOLD) &
        (pairs["delta_qty_pct"] < QTY_THRESHOLD)
    )
    suspects = (
        pairs[suspects_mask][[
            "trade_id_1", "trade_id_2",
            "isin", "trader_id_hash", "trade_date",
            "price_1", "price_2", "delta_price_pct",
            "quantity_1", "quantity_2", "delta_qty_pct",
        ]]
        .sort_values(["trader_id_hash", "trade_date", "isin"])
        .reset_index(drop=True)
    )
    LOG.info(f"Paires analysées: {len(pairs):,}")
    LOG.info(f"Paires suspectes retenues (MAR Art. 12): {len(suspects):,}")
    return suspects


def print_report(suspects: pd.DataFrame) -> None:
    LOG.info(divider("Rapport - Wash Trading", char="="))
    if suspects.empty:
        LOG.info("Aucune paire suspecte détectée.")
        return

    LOG.info(f"Traders impliqués: {suspects['trader_id_hash'].nunique()}")
    LOG.info(f"ISIN impliqués: {suspects['isin'].nunique()}")

    by_trader = (
        suspects.groupby("trader_id_hash")
        .agg(n_paires=("trade_id_1", "count"),
             n_isin=("isin", "nunique"))
        .sort_values("n_paires", ascending=False)
        .head(10)
    )
    LOG.info("Top 10 traders par nombre de paires suspectes:")
    LOG.info("\n" + by_trader.to_string())

    LOG.info("Échantillon (5 premières paires):")
    LOG.info("\n" + suspects.head(5).to_string(index=False))


def main():
    df_clean = pd.read_csv(CLEAN_DATASET, low_memory=False)
    suspects = detect_wash_trades(df_clean)
    print_report(suspects)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    suspects.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    LOG.info(f"Export CSV: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
