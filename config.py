"""
Projet TradeCleanse - Configuration centrale
Auteur: Imane EL MOUKADEM
Date: 23/04/2026
Cours: DCLE821 - Atelier Data Cleansing
"""

from pathlib import Path

# Chemins du projet
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"
DELIVERABLES_DIR = ROOT_DIR / "livrables"

RAW_DATASET = DATA_DIR / "tradecleanse_raw.csv"
CLEAN_DATASET = DATA_DIR / "tradecleanse_clean.csv"
LOG_FILE = ROOT_DIR / "pipeline_execution.log"

# Marqueurs de valeurs manquantes rencontrés dans les exports des 3 sources
MISSING_MARKERS = [
    "N/A", "n/a", "NA", "na", "#N/A", "#N/A N/A",
    "#VALUE!", "#REF!", "#DIV/0!", "#NUM!", "#NAME?", "#NULL!",
    "-", "--", "---",
    "NULL", "null", "Null",
    "NaN", "nan", "NAN",
    "nd", "ND", "n.d.", "N.D.",
    "none", "None", "NONE",
    "?", "unknown", "UNKNOWN",
    "", " ",
]

# Sentinelles numériques par colonne (codes "donnée absente" des systèmes sources)
NUMERIC_NULL_CODES = {
    "country_risk":   [99999, -1, 999, -999],
    "volatility_30d": [9999, -999, -9999, 99999],
    "notional_eur":   [0.0],
    "price":          [0.0],
    "bid":            [0.0],
    "ask":            [0.0],
    "quantity":       [-9999, 99999999],
}

# Types cibles post-nettoyage
COLUMN_TYPES = {
    "trade_id":        "string",
    "counterparty_id": "string",
    "asset_class":     "category",
    "notional_eur":    "float64",
    "quantity":        "Int64",
    "trader_id":       "string",
    "isin":            "string",
    "price":           "float64",
    "bid":             "float64",
    "ask":             "float64",
    "mid_price":       "float64",
    "volume_j":        "Int64",
    "volatility_30d":  "float64",
    "counterparty_name": "string",
    "credit_rating":   "category",
    "default_flag":    "Int64",
    "sector":          "string",
    "country_risk":    "float64",
}

DATE_COLUMNS = ["trade_date", "settlement_date"]

# Colonnes par origine
MUREX_COLUMNS = [
    "trade_id", "counterparty_id", "asset_class",
    "notional_eur", "quantity", "trader_id",
    "trade_date", "settlement_date",
]
BLOOMBERG_COLUMNS = [
    "isin", "price", "bid", "ask", "mid_price",
    "volume_j", "volatility_30d",
]
REFINITIV_COLUMNS = [
    "counterparty_name", "credit_rating", "default_flag",
    "sector", "country_risk",
]

# Données personnelles à hacher (RGPD Art. 4(1) + BCBS 239)
PRIVATE_FIELDS = ["counterparty_name", "trader_id", "counterparty_id"]

# Référentiel métier
ALLOWED_ASSETS = {"equity", "bond", "derivative", "fx"}
ALLOWED_RATINGS = {"AAA", "AA", "A", "BBB", "BB", "B", "CCC", "D"}
INVESTMENT_GRADE = {"aaa", "aa", "a"}

# Mapping exhaustif asset_class - couvre Bloomberg, Murex, saisie manuelle
ASSET_ALIASES = {
    # equity
    "equity": "equity", "eq": "equity", "equities": "equity",
    "action": "equity", "actions": "equity",
    "stock": "equity", "stocks": "equity",
    "share": "equity", "shares": "equity",
    "titre": "equity", "titres": "equity", "eqty": "equity",
    # bond
    "bond": "bond", "bonds": "bond", "fi": "bond",
    "fixed income": "bond", "fixedincome": "bond",
    "obligation": "bond", "obligations": "bond",
    "oblig": "bond", "obl": "bond",
    "taux": "bond", "rate": "bond", "rates": "bond",
    "credit": "bond", "bnd": "bond",
    # derivative
    "derivative": "derivative", "derivatives": "derivative",
    "deriv": "derivative", "drv": "derivative",
    "dérivé": "derivative", "dérivés": "derivative",
    "derive": "derivative", "derives": "derivative",
    "produit derive": "derivative", "produits derives": "derivative",
    "option": "derivative", "options": "derivative",
    "future": "derivative", "futures": "derivative",
    "swap": "derivative", "swaps": "derivative",
    "forward": "derivative", "forwards": "derivative",
    # fx
    "fx": "fx", "curr": "fx", "currency": "fx", "currencies": "fx",
    "change": "fx", "forex": "fx",
    "devise": "fx", "devises": "fx",
    "foreign exchange": "fx",
}

# Paramètres du pipeline (modifications vs version originale documentées ci-dessous)
MID_PRICE_TOLERANCE = 0.005      # resserré de 1% à 0.5% - rigidité accrue BCBS 239
PRICE_SPREAD_TOLERANCE = 0.005
IQR_MULTIPLIER = 2.0             # passé de 1.5 à 2.0 - moins agressif sur outliers
WINSORIZE_LOW = 0.02             # p2% au lieu de p1%
WINSORIZE_HIGH = 0.98
COLUMN_DROP_NAN_THRESHOLD = 0.75 # 75% au lieu de 70%
ISOLATION_CONTAMINATION = 0.03   # 3% au lieu de 2% - plus sensible
ISOLATION_TREES = 150

# Graphiques - palette sobre (pas de rouge vif)
CHART_COLORS = {
    "good":     "#2E8B57",
    "warn":     "#D4A017",
    "bad":      "#B22222",
    "neutral":  "#6C757D",
    "primary":  "#2B5F8E",
    "accent":   "#6F42C1",
    "bg":       "#FFFFFF",
    "text":     "#212529",
}
