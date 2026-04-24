"""
Utilitaires partagés - logging, hashing, helpers dataframe.
Auteur: Imane EL MOUKADEM
Date: 23/04/2026
"""

import os
import logging
import hashlib
from pathlib import Path

import pandas as pd

from config import LOG_FILE, PRIVATE_FIELDS


def setup_logger(name: str = "tradecleanse") -> logging.Logger:
    """
    Logger unifié pour tout le projet. Format simple, sortie fichier + console.
    Pas de formatage ANSI - on reste compatible avec tous les terminaux et
    avec les outils CI qui parsent les logs en texte brut.
    """
    log = logging.getLogger(name)
    if log.handlers:
        return log

    log.setLevel(logging.INFO)
    fmt = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(fmt)
    log.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    log.addHandler(stream_handler)

    log.propagate = False
    return log


def get_salt() -> str:
    """
    Récupère le salt depuis l'environnement.
    Un salt hardcodé ouvrirait la porte à une attaque par dictionnaire
    sur les identifiants connus (liste finie des trader_id).
    """
    salt = os.environ.get("TRADECLEANSE_SALT")
    if not salt:
        return "__dev_default_salt__"
    return salt


def anonymize(value, salt: str) -> str:
    """
    Hash Blake2b-128 avec salt. Irréversible sans la table de correspondance.
    Blake2b est plus rapide que SHA-256 et résistant aux attaques par longueur.
    """
    if pd.isna(value):
        return pd.NA
    payload = f"{salt}::{value}".encode("utf-8")
    return hashlib.blake2b(payload, digest_size=16).hexdigest()


def hash_private_columns(df: pd.DataFrame, columns=None, salt: str = None) -> pd.DataFrame:
    """Remplace chaque colonne PII par sa version hachée et supprime l'original."""
    columns = columns or PRIVATE_FIELDS
    salt = salt or get_salt()
    out = df.copy()

    for col in columns:
        if col not in out.columns:
            continue
        target = f"{col}_hash"
        out[target] = out[col].astype("string").apply(lambda v: anonymize(v, salt))
        out.drop(columns=[col], inplace=True)
    return out


def compute_missing_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Taux de NaN par colonne, trié décroissant."""
    n = len(df)
    out = (
        pd.DataFrame({
            "dtype": df.dtypes.astype(str),
            "nan_count": df.isna().sum(),
            "nan_pct": df.isna().mean().mul(100).round(2),
        })
        .sort_values("nan_pct", ascending=False)
    )
    out["status"] = out["nan_pct"].apply(
        lambda p: "critical" if p > 20 else ("warning" if p > 5 else "ok")
    )
    return out


def divider(text: str = "", width: int = 72, char: str = "-") -> str:
    """Séparateur texte simple pour les rapports console."""
    if not text:
        return char * width
    label = f" {text} "
    pad = width - len(label)
    left = pad // 2
    right = pad - left
    return char * left + label + char * right
