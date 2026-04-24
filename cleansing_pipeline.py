"""
Pipeline de nettoyage du dataset TradeCleanse.

Projet: TradeCleanse - DCLE821
Client fictif: QuantAxis Capital
Auteur: Imane EL MOUKADEM
Date: 23/04/2026

Pipeline composé de 10 étapes indépendantes orchestrées par la classe
CleansingPipeline. Chaque étape logge le nombre de lignes avant/après
et les corrections appliquées.

Le dataset brut n'est JAMAIS modifié - on travaille exclusivement sur
des copies. Le résultat est sauvegardé dans data/tradecleanse_clean.csv.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt

from config import (
    RAW_DATASET, CLEAN_DATASET, OUTPUT_DIR,
    MISSING_MARKERS, NUMERIC_NULL_CODES, DATE_COLUMNS,
    ASSET_ALIASES, ALLOWED_ASSETS, INVESTMENT_GRADE,
    PRIVATE_FIELDS,
    MID_PRICE_TOLERANCE, PRICE_SPREAD_TOLERANCE,
    IQR_MULTIPLIER, WINSORIZE_LOW, WINSORIZE_HIGH,
    COLUMN_DROP_NAN_THRESHOLD,
    ISOLATION_CONTAMINATION, ISOLATION_TREES,
    CHART_COLORS,
)
from utils import setup_logger, hash_private_columns, get_salt, divider

warnings.filterwarnings("ignore")
LOG = setup_logger()


@dataclass
class StepReport:
    name: str
    rows_before: int
    rows_after: int
    details: str = ""

    @property
    def rows_removed(self) -> int:
        return self.rows_before - self.rows_after


class CleansingPipeline:
    """
    10 étapes de nettoyage appliquées séquentiellement.
    Chaque méthode _step_N reçoit et renvoie un DataFrame.
    """

    def __init__(self, source_path: Path = RAW_DATASET,
                 target_path: Path = CLEAN_DATASET):
        self.source_path = source_path
        self.target_path = target_path
        self.history: list[StepReport] = []
        self.df_raw: pd.DataFrame | None = None

    # ------------------------------------------------------------
    # Point d'entrée
    # ------------------------------------------------------------
    def run(self) -> pd.DataFrame:
        LOG.info(divider("Démarrage pipeline de nettoyage", char="="))

        self.df_raw = pd.read_csv(self.source_path, low_memory=False)
        df = self.df_raw.copy()
        LOG.info(f"Dataset chargé: {df.shape}")

        steps = [
            ("Sentinelles",       self._step_sentinels),
            ("Déduplication",     self._step_duplicates),
            ("Typage",            self._step_types),
            ("Asset class",       self._step_asset_class),
            ("Cohérence métier",  self._step_financial_consistency),
            ("Bornes métier",     self._step_business_ranges),
            ("Outliers",          self._step_outliers),
            ("Imputation NaN",    self._step_missing_values),
            ("Pseudonymisation",  self._step_privacy),
            ("Finalisation",      self._step_finalize),
        ]
        for step_name, step_fn in steps:
            LOG.info(divider(f"Étape: {step_name}"))
            n_before = len(df)
            df = step_fn(df)
            n_after = len(df)
            self.history.append(StepReport(step_name, n_before, n_after))
            LOG.info(f"[{step_name}] {n_before:,} -> {n_after:,} lignes")

        self._save(df)
        self._summary(df)
        return df

    # ------------------------------------------------------------
    # Étape 1 - Valeurs sentinelles
    # ------------------------------------------------------------
    def _step_sentinels(self, df: pd.DataFrame) -> pd.DataFrame:
        nan_before = df.isna().sum().sum()

        # Sentinelles textuelles
        text_cols = df.select_dtypes(include=["object", "string"]).columns
        n_text = 0
        for col in text_cols:
            mask = df[col].isin(MISSING_MARKERS)
            n_text += int(mask.sum())
            df.loc[mask, col] = np.nan

        # Sentinelles numériques - codes "donnée absente" des systèmes sources
        n_num = 0
        for col, codes in NUMERIC_NULL_CODES.items():
            if col not in df.columns:
                continue
            df[col] = pd.to_numeric(df[col], errors="coerce")
            mask = df[col].isin(codes)
            n_num += int(mask.sum())
            df.loc[mask, col] = np.nan

        nan_after = df.isna().sum().sum()
        LOG.info(f"Sentinelles textuelles remplacées: {n_text:,}")
        LOG.info(f"Sentinelles numériques remplacées: {n_num:,}")
        LOG.info(f"NaN totaux: {nan_before:,} -> {nan_after:,} (+{nan_after - nan_before:,})")
        return df

    # ------------------------------------------------------------
    # Étape 2 - Déduplication
    # ------------------------------------------------------------
    def _step_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        # 2a. Doublons exacts - resoumissions techniques (double-clic, retry Murex)
        # On garde le premier: l'ordre d'arrivée dans Murex est FIFO
        before = len(df)
        n_exact = int(df.duplicated(keep="first").sum())
        df = df.drop_duplicates(keep="first")
        LOG.info(f"Doublons exacts retirés: {n_exact:,}")

        # 2b. Doublons sur trade_id - amendements successifs du même trade
        # On garde le plus récent (dernier amendement back-office validé)
        if "trade_id" in df.columns and "trade_date" in df.columns:
            df["trade_date"] = pd.to_datetime(df["trade_date"], format="mixed", errors="coerce")
            n_tid_all = int(df["trade_id"].duplicated(keep=False).sum())
            n_uniq_tid = df.loc[df["trade_id"].duplicated(keep=False), "trade_id"].nunique()

            if n_tid_all > 0:
                df = (
                    df
                    .sort_values(["trade_id", "trade_date"],
                                 ascending=[True, False], na_position="last")
                    .drop_duplicates(subset="trade_id", keep="first")
                    .sort_index()
                )
                removed = n_tid_all - n_uniq_tid
                LOG.info(f"Doublons trade_id (amendements): {removed:,} retirés")

        assert df["trade_id"].duplicated().sum() == 0, "Doublons trade_id résiduels"
        LOG.info(f"Total lignes retirées: {before - len(df):,}")
        return df

    # ------------------------------------------------------------
    # Étape 3 - Typage des colonnes
    # ------------------------------------------------------------
    def _step_types(self, df: pd.DataFrame) -> pd.DataFrame:
        nan_before = df.isna().sum()

        # Dates - formats mixtes tolérés (ISO + FR). Cast systématique.
        for col in DATE_COLUMNS:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], format="mixed", errors="coerce")

        # Floats
        float_cols = ["bid", "ask", "mid_price", "price",
                      "notional_eur", "volatility_30d", "country_risk"]
        for col in float_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

        # Integers nullables - Int64 gère les NaN là où int64 plante
        int_cols = ["quantity", "volume_j"]
        for col in int_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

        # Catégorielles - strip + lower AVANT passage en category
        cat_cols = ["asset_class", "credit_rating", "sector"]
        for col in cat_cols:
            if col not in df.columns:
                continue
            df[col] = (
                df[col].astype("string")
                .str.strip()
                .str.lower()
                .astype("category")
            )

        nan_after = df.isna().sum()
        for col in df.columns:
            delta = int(nan_after[col] - nan_before[col])
            if delta > 0:
                LOG.info(f"  [{col}] {delta} valeurs coercées vers NaN")
        return df

    # ------------------------------------------------------------
    # Étape 4 - Normalisation asset_class
    # ------------------------------------------------------------
    def _step_asset_class(self, df: pd.DataFrame) -> pd.DataFrame:
        if "asset_class" not in df.columns:
            return df

        before_nan = int(df["asset_class"].isna().sum())
        before_counts = df["asset_class"].value_counts(dropna=False)
        LOG.info(f"Valeurs avant mapping:\n{before_counts.to_string()}")

        df["asset_class"] = (
            df["asset_class"]
            .astype("string")
            .str.strip()
            .str.lower()
            .map(ASSET_ALIASES)
            .astype("category")
        )

        after_nan = int(df["asset_class"].isna().sum())
        newly_nan = after_nan - before_nan
        unique_cats = set(df["asset_class"].dropna().unique().tolist())
        invalid = unique_cats - ALLOWED_ASSETS

        LOG.info(f"Valeurs post-mapping: {sorted(unique_cats)}")
        LOG.info(f"Valeurs hors référentiel (-> NaN): {newly_nan}")
        assert invalid == set(), f"Catégories invalides résiduelles: {invalid}"
        return df

    # ------------------------------------------------------------
    # Étape 5 - Cohérence financière
    # ------------------------------------------------------------
    def _step_financial_consistency(self, df: pd.DataFrame) -> pd.DataFrame:
        # 5a. settlement_date < trade_date -> NaT
        # Reconstruction T+2 mécanique serait fausse pour bonds/derivatives
        ok = df["trade_date"].notna() & df["settlement_date"].notna()
        mask = ok & (df["settlement_date"] < df["trade_date"])
        df.loc[mask, "settlement_date"] = pd.NaT
        LOG.info(f"5a. settlement_date invalide -> NaT: {int(mask.sum())}")

        # 5b. bid >= ask -> NaN les deux colonnes
        # On ignore lequel est erroné, on ne peut pas trancher
        ok = df["bid"].notna() & df["ask"].notna()
        mask = ok & (df["bid"] >= df["ask"])
        df.loc[mask, ["bid", "ask"]] = np.nan
        LOG.info(f"5b. bid >= ask (fourchette invalide) -> NaN: {int(mask.sum())}")

        # 5c. mid_price recalculé quand bid et ask disponibles
        # Tolérance serrée à 0.5% (vs 1% par défaut) - exigence BCBS 239
        ok = df["bid"].notna() & df["ask"].notna()
        theoretical_mid = (df["bid"] + df["ask"]) / 2
        with np.errstate(divide="ignore", invalid="ignore"):
            rel_diff = (df["mid_price"] - theoretical_mid).abs() / theoretical_mid.replace(0, np.nan)
        mask_incoherent = ok & df["mid_price"].notna() & (rel_diff > MID_PRICE_TOLERANCE)
        df.loc[ok, "mid_price"] = theoretical_mid[ok].round(6)
        LOG.info(
            f"5c. mid_price incohérent (écart > {MID_PRICE_TOLERANCE*100:.1f}%): "
            f"{int(mask_incoherent.sum())} | recalculé sur {int(ok.sum())}"
        )

        # 5d. price hors [bid*(1-tol), ask*(1+tol)] -> remplacé par mid_price
        # Pas de NaN: price est colonne critique, NaN bloquerait le notionnel
        ok = df["bid"].notna() & df["ask"].notna() & df["price"].notna()
        mask = ok & (
            (df["price"] < df["bid"] * (1 - PRICE_SPREAD_TOLERANCE)) |
            (df["price"] > df["ask"] * (1 + PRICE_SPREAD_TOLERANCE))
        )
        df.loc[mask, "price"] = df.loc[mask, "mid_price"]
        LOG.info(f"5d. price hors fourchette -> mid_price: {int(mask.sum())}")

        # 5e. notional < 0 -> valeur absolue
        # Présume une inversion de signe comptable, pas une erreur de fond
        mask = df["notional_eur"].notna() & (df["notional_eur"] < 0)
        df.loc[mask, "notional_eur"] = df.loc[mask, "notional_eur"].abs()
        LOG.info(f"5e. notional_eur < 0 -> abs(): {int(mask.sum())}")

        # 5f. Investment-grade + default=1 -> on invalide le rating
        # default_flag est factuel (90j), rating peut être obsolète
        ok = df["credit_rating"].notna() & df["default_flag"].notna()
        mask = (
            ok &
            df["credit_rating"].astype("string").str.lower().isin(INVESTMENT_GRADE) &
            (df["default_flag"] == 1)
        )
        df["credit_rating"] = df["credit_rating"].astype("string")
        df.loc[mask, "credit_rating"] = pd.NA
        df["credit_rating"] = df["credit_rating"].astype("category")
        LOG.info(f"5f. Rating IG + default=1 -> rating NaN: {int(mask.sum())}")
        return df

    # ------------------------------------------------------------
    # Étape 6 - Bornes métier
    # ------------------------------------------------------------
    def _step_business_ranges(self, df: pd.DataFrame) -> pd.DataFrame:
        # country_risk [0, 100] - NaN (donnée périphérique, pas de suppression)
        mask = df["country_risk"].notna() & (
            (df["country_risk"] < 0) | (df["country_risk"] > 100)
        )
        df.loc[mask, "country_risk"] = np.nan
        LOG.info(f"country_risk hors [0,100] -> NaN: {int(mask.sum())}")

        # volatility_30d [0.1, 200] - NaN (servirait en VaR / stress)
        mask = df["volatility_30d"].notna() & (
            (df["volatility_30d"] < 0.1) | (df["volatility_30d"] > 200)
        )
        df.loc[mask, "volatility_30d"] = np.nan
        LOG.info(f"volatility_30d hors [0.1,200] -> NaN: {int(mask.sum())}")

        # default_flag binaire - NaN (imputation possible ensuite)
        mask = df["default_flag"].notna() & ~df["default_flag"].isin([0, 1])
        df.loc[mask, "default_flag"] = pd.NA
        LOG.info(f"default_flag hors {{0,1}} -> NaN: {int(mask.sum())}")

        # quantity > 0 - suppression obligatoire (non reconstruisible)
        before = len(df)
        mask = df["quantity"].notna() & (df["quantity"] <= 0)
        df = df[~mask].copy()
        LOG.info(f"quantity <= 0 -> ligne supprimée: {before - len(df)}")
        return df

    # ------------------------------------------------------------
    # Étape 7 - Outliers (IQR univarié + Isolation Forest multivarié)
    # ------------------------------------------------------------
    def _step_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        # Boxplots diagnostiques AVANT traitement
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle("Boxplots avant traitement - diagnostic outliers",
                     fontsize=12, fontweight="bold")

        cols_iqr = ["notional_eur", "volatility_30d", "volume_j"]
        iqr_stats = {}
        for ax, col in zip(axes, cols_iqr):
            if col not in df.columns:
                continue
            s = df[col].dropna()
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            lo = q1 - IQR_MULTIPLIER * iqr
            hi = q3 + IQR_MULTIPLIER * iqr
            mask = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
            iqr_stats[col] = {"low": lo, "high": hi, "n_out": int(mask.sum())}

            ax.boxplot(s, vert=True, patch_artist=True,
                       boxprops=dict(facecolor="#D9E6F2"),
                       medianprops=dict(color=CHART_COLORS["bad"], linewidth=2))
            ax.set_title(f"{col}\n{iqr_stats[col]['n_out']} outliers (IQRx{IQR_MULTIPLIER})",
                         fontsize=9)
            ax.set_ylabel(col)
            LOG.info(
                f"IQR [{col}] Q1={q1:.2f} Q3={q3:.2f} IQR={iqr:.2f} "
                f"bornes=[{lo:.2f}, {hi:.2f}] outliers={iqr_stats[col]['n_out']}"
            )

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "07_boxplots_outliers.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        # Winsorisation notional_eur à [p2, p98] - conserve les gros trades légitimes
        p_lo = df["notional_eur"].quantile(WINSORIZE_LOW)
        p_hi = df["notional_eur"].quantile(WINSORIZE_HIGH)
        n_winsor = int(
            (df["notional_eur"].notna() &
             ((df["notional_eur"] < p_lo) | (df["notional_eur"] > p_hi))).sum()
        )
        df["notional_eur"] = df["notional_eur"].clip(lower=p_lo, upper=p_hi)
        LOG.info(
            f"notional_eur winsorisé [{p_lo:.0f}, {p_hi:.0f}] - {n_winsor} valeurs ajustées"
        )

        # volatility_30d et volume_j flaggés (stress-test peut avoir valeurs extrêmes)
        for col in ["volatility_30d", "volume_j"]:
            stats = iqr_stats.get(col)
            if stats is None:
                continue
            mask = df[col].notna() & (
                (df[col] < stats["low"]) | (df[col] > stats["high"])
            )
            df[f"{col}_outlier_flag"] = mask.astype("Int64")
            LOG.info(f"{col}_outlier_flag: {int(mask.sum())} flagés")

        # Isolation Forest multivarié - pattern cross-colonnes
        features = ["price", "volume_j", "volatility_30d", "notional_eur"]
        sub = df[features].copy()
        complete = sub.notna().all(axis=1)

        df["is_anomaly_multivariate"] = 0
        if complete.sum() > 50:
            iso = IsolationForest(
                n_estimators=ISOLATION_TREES,
                contamination=ISOLATION_CONTAMINATION,
                random_state=7,
                n_jobs=-1,
            )
            preds = iso.fit_predict(sub[complete])
            anomaly_idx = sub[complete].index[preds == -1]
            df.loc[anomaly_idx, "is_anomaly_multivariate"] = 1
            LOG.info(
                f"Isolation Forest: {len(anomaly_idx)} anomalies multivariées / "
                f"{int(complete.sum())} lignes complètes "
                f"(contamination={ISOLATION_CONTAMINATION})"
            )
        else:
            LOG.warning("Isolation Forest ignoré - trop peu de lignes complètes")
        return df

    # ------------------------------------------------------------
    # Étape 8 - Valeurs manquantes
    # ------------------------------------------------------------
    def _step_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        n_total = len(df)
        nan_rates = df.isna().mean()
        LOG.info("Taux NaN avant imputation (>0%):")
        for col, r in nan_rates[nan_rates > 0].sort_values(ascending=False).items():
            LOG.info(f"  {col}: {r*100:.1f}%")

        # 8a. Colonnes avec > seuil NaN -> suppression
        to_drop = [c for c, r in nan_rates.items() if r > COLUMN_DROP_NAN_THRESHOLD]
        if to_drop:
            df = df.drop(columns=to_drop)
            LOG.info(f"Colonnes supprimées (>{COLUMN_DROP_NAN_THRESHOLD*100:.0f}% NaN): {to_drop}")

        # 8b. trade_id manquant -> suppression de ligne (non reconstruisible)
        before = len(df)
        df = df[df["trade_id"].notna()].copy()
        LOG.info(f"Lignes sans trade_id supprimées: {before - len(df)}")

        # 8c. settlement_date recalculé en T+2 ouvré + flag de traçabilité
        if {"trade_date", "settlement_date"} <= set(df.columns):
            for col in ("trade_date", "settlement_date"):
                if not pd.api.types.is_datetime64_any_dtype(df[col]):
                    df[col] = pd.to_datetime(df[col], format="mixed", errors="coerce")
            mask = df["settlement_date"].isna() & df["trade_date"].notna()
            df["settlement_date_was_missing"] = mask.astype("Int64")
            df.loc[mask, "settlement_date"] = (
                df.loc[mask, "trade_date"] + pd.offsets.BusinessDay(2)
            )
            LOG.info(f"settlement_date recalculé T+2: {int(mask.sum())}")

        # 8d. credit_rating: ne PAS imputer le mode (risque de donner IG à un défaut)
        # Logique: si default_flag=1 -> "d", sinon "nr" (not rated, traité comme BB)
        if {"credit_rating", "default_flag"} <= set(df.columns):
            df["credit_rating_was_missing"] = df["credit_rating"].isna().astype("Int64")
            df["credit_rating"] = df["credit_rating"].astype("string")
            mask_def = df["credit_rating"].isna() & (df["default_flag"] == 1)
            mask_nr = df["credit_rating"].isna() & (df["default_flag"] != 1)
            df.loc[mask_def, "credit_rating"] = "d"
            df.loc[mask_nr, "credit_rating"] = "nr"
            df["credit_rating"] = df["credit_rating"].astype("category")
            LOG.info(
                f"credit_rating imputé: {int(mask_def.sum())} -> 'd', "
                f"{int(mask_nr.sum())} -> 'nr'"
            )

        # 8e. Numériques: médiane + flag
        numeric_cols = ["price", "bid", "ask", "mid_price",
                        "notional_eur", "volatility_30d", "country_risk"]
        for col in numeric_cols:
            if col not in df.columns:
                continue
            n_nan = int(df[col].isna().sum())
            if n_nan == 0:
                continue
            med = df[col].median()
            df[f"{col}_was_missing"] = df[col].isna().astype("Int64")
            df[col] = df[col].fillna(med)
            LOG.info(f"  [{col}] {n_nan} NaN -> médiane={med:.4f}")

        # 8f. Entiers: médiane arrondie
        for col in ["quantity", "volume_j"]:
            if col not in df.columns:
                continue
            n_nan = int(df[col].isna().sum())
            if n_nan == 0:
                continue
            med = int(round(df[col].median()))
            df[f"{col}_was_missing"] = df[col].isna().astype("Int64")
            df[col] = df[col].fillna(med)
            LOG.info(f"  [{col}] {n_nan} NaN -> médiane_int={med}")

        # 8g. Catégorielles: mode
        for col in ["asset_class", "sector"]:
            if col not in df.columns:
                continue
            n_nan = int(df[col].isna().sum())
            if n_nan == 0:
                continue
            mode_val = df[col].mode()[0]
            df[f"{col}_was_missing"] = df[col].isna().astype("Int64")
            df[col] = df[col].fillna(mode_val)
            LOG.info(f"  [{col}] {n_nan} NaN -> mode='{mode_val}'")

        # 8h. Passe de cohérence post-imputation
        # Quand bid/ask ont été imputés à la médiane globale, le mid_price
        # et le price peuvent se retrouver hors fourchette. On re-aligne.
        if {"bid", "ask", "mid_price"} <= set(df.columns):
            # Recalcul systématique du mid_price sur les lignes imputées
            imputed_bid_ask = (
                df.get("bid_was_missing", pd.Series(0, index=df.index)).fillna(0).astype(int) |
                df.get("ask_was_missing", pd.Series(0, index=df.index)).fillna(0).astype(int)
            ).astype(bool)
            if imputed_bid_ask.any():
                df.loc[imputed_bid_ask, "mid_price"] = (
                    (df.loc[imputed_bid_ask, "bid"] + df.loc[imputed_bid_ask, "ask"]) / 2
                )
                LOG.info(f"mid_price ré-aligné sur bid/ask imputés: {int(imputed_bid_ask.sum())}")

        if {"bid", "ask", "price"} <= set(df.columns):
            # Price qui sort de la fourchette après imputation -> clamp sur mid_price
            mask_out = (
                df["price"].notna() & df["bid"].notna() & df["ask"].notna() &
                ((df["price"] < df["bid"] * (1 - PRICE_SPREAD_TOLERANCE)) |
                 (df["price"] > df["ask"] * (1 + PRICE_SPREAD_TOLERANCE)))
            )
            if mask_out.any():
                df.loc[mask_out, "price"] = (df.loc[mask_out, "bid"] + df.loc[mask_out, "ask"]) / 2
                LOG.info(f"price ré-aligné dans la fourchette bid/ask: {int(mask_out.sum())}")

        LOG.info(f"NaN résiduels: {int(df.isna().sum().sum())}")
        return df

    # ------------------------------------------------------------
    # Étape 9 - Pseudonymisation PII
    # ------------------------------------------------------------
    def _step_privacy(self, df: pd.DataFrame) -> pd.DataFrame:
        salt = get_salt()
        if salt == "__dev_default_salt__":
            LOG.warning("Salt par défaut actif - définir TRADECLEANSE_SALT en production")

        before_cols = set(df.columns)
        df = hash_private_columns(df, columns=PRIVATE_FIELDS, salt=salt)
        removed = before_cols - set(df.columns)
        added = set(df.columns) - before_cols

        for col in removed:
            LOG.info(f"Colonne PII supprimée: {col}")
        for col in added:
            LOG.info(f"Colonne hash ajoutée: {col}")

        # Garde-fou: aucune PII en clair ne doit subsister
        residual = [c for c in PRIVATE_FIELDS if c in df.columns]
        assert not residual, f"PII non anonymisées: {residual}"
        return df

    # ------------------------------------------------------------
    # Étape 10 - Finalisation
    # ------------------------------------------------------------
    def _step_finalize(self, df: pd.DataFrame) -> pd.DataFrame:
        # On laisse passer - la sauvegarde est faite dans run()
        return df

    # ------------------------------------------------------------
    # Sauvegarde + résumé
    # ------------------------------------------------------------
    def _save(self, df: pd.DataFrame) -> None:
        self.target_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.target_path, index=False, encoding="utf-8-sig")
        LOG.info(f"Dataset nettoyé sauvegardé: {self.target_path}")

    def _summary(self, df: pd.DataFrame) -> None:
        LOG.info(divider("Bilan de qualité", char="="))

        raw_rows, raw_cols = self.df_raw.shape
        clean_rows, clean_cols = df.shape

        completeness_raw = 1 - self.df_raw.isna().mean().mean()
        completeness_clean = 1 - df.isna().mean().mean()

        dup_raw = int(self.df_raw.duplicated().sum())
        dup_clean = int(df.duplicated().sum())

        uniqueness_raw = 1 - dup_raw / raw_rows
        uniqueness_clean = 1 - dup_clean / clean_rows

        dqs_raw = (completeness_raw * 0.6 + uniqueness_raw * 0.4) * 100
        dqs_clean = (completeness_clean * 0.6 + uniqueness_clean * 0.4) * 100

        LOG.info(f"Lignes:            {raw_rows:,} -> {clean_rows:,}")
        LOG.info(f"Colonnes:          {raw_cols:,} -> {clean_cols:,}")
        LOG.info(f"Complétude:        {completeness_raw*100:5.2f}% -> {completeness_clean*100:5.2f}%")
        LOG.info(f"Unicité:           {uniqueness_raw*100:5.2f}% -> {uniqueness_clean*100:5.2f}%")
        LOG.info(f"DQS (pondéré):     {dqs_raw:5.1f} -> {dqs_clean:5.1f} / 100")

        LOG.info(divider("Détail par étape"))
        for step in self.history:
            LOG.info(f"{step.name:<20} | {step.rows_before:,} -> {step.rows_after:,}"
                     f" (delta {step.rows_removed:+,})")


def main():
    pipeline = CleansingPipeline()
    pipeline.run()
    LOG.info("Pipeline terminé.")


if __name__ == "__main__":
    main()
