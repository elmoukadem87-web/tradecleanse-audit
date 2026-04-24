# TradeCleanse

**Atelier Data Cleansing – DCLE821 – Mastère Expert IA 2025/2026**

Auteur : Imane EL MOUKADEM
Date de rendu : 23/04/2026

---

## Le projet en deux phrases

QuantAxis Capital, un hedge fund fictif gérant 2,3 Md EUR d'actifs, consolide trois flux de données de trading (Murex, Bloomberg, Refinitiv) pour alimenter un modèle de risque de contrepartie. Ma mission est d'auditer ce dataset, de le nettoyer selon les règles métier et de certifier qu'il est utilisable par les modèles de risque – en respectant les exigences réglementaires BCBS 239 et RGPD.

## Architecture du code

Plutôt que de concentrer toute la logique dans quelques scripts monolithiques, j'ai organisé le projet autour de classes responsables d'une étape du pipeline. La configuration est centralisée dans `config.py` et les utilitaires communs dans `utils.py`.

```
tradecleanse-imane/
├── config.py                   Constantes, mappings, seuils
├── utils.py                    Logging, hachage Blake2b, helpers
├── audit_dataset.py            Classe DatasetAuditor (profiling + visu)
├── cleansing_pipeline.py       Classe CleansingPipeline (10 étapes)
├── quality_validation.py       Classe QualityValidator (14 expectations)
├── wash_detection.py           Bonus 1 - MAR Article 12
├── drift_monitoring.py         Bonus 2 - Kolmogorov-Smirnov
├── ml_impact_study.py          Bonus 3 - comparaison RF raw vs clean
├── data/
│   ├── tradecleanse_raw.csv    Dataset brut (immuable)
│   ├── tradecleanse_clean.csv  Dataset nettoyé (généré)
│   └── *.csv                   Rapports CSV (validation, drift, wash, ml)
├── outputs/
│   └── *.png                   Dashboards et graphiques
├── livrables/
│   ├── rapport_audit.docx
│   └── note_bcbs239.md
├── requirements.txt
└── README.md
```

## Mise en place

Python 3.10 ou supérieur recommandé (usage de `dataclasses` et annotations de types modernes).

```bash
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
.venv\Scripts\activate           # Windows
pip install -r requirements.txt
```

En production, définir un salt de hachage dédié (variable d'environnement). Sans ce salt, un attaquant connaissant la liste des `trader_id` Murex pourrait inverser le hash par dictionnaire.

```bash
export TRADECLEANSE_SALT="une_chaine_longue_et_aleatoire"
```

## Ordre d'exécution

Les scripts s'enchaînent linéairement. Il faut lancer `audit_dataset.py` et `cleansing_pipeline.py` avant le reste (les autres consomment `tradecleanse_clean.csv`).

```bash
python audit_dataset.py          # audit + anomalies + graphe profiling
python cleansing_pipeline.py     # 10 étapes -> tradecleanse_clean.csv
python quality_validation.py     # 14 expectations -> score
python wash_detection.py         # bonus 1
python drift_monitoring.py       # bonus 2
python ml_impact_study.py        # bonus 3
```

## Le dataset

`tradecleanse_raw.csv` : 8 950 lignes, 20 colonnes, période 180 jours (2024), 47 contreparties.

| Colonne | Type | Source | Description |
|---|---|---|---|
| `trade_id` | string | Murex | Identifiant unique de la transaction |
| `counterparty_id` | string | Murex | Identifiant de la contrepartie |
| `counterparty_name` | string | Refinitiv | Raison sociale |
| `isin` | string | Bloomberg | Code ISIN 12 caractères |
| `trade_date` | date | Murex | Date d'exécution |
| `settlement_date` | date | Murex | Date de règlement (T+2 pour actions) |
| `asset_class` | category | Murex | equity / bond / derivative / fx |
| `notional_eur` | float | Murex | Montant notionnel en EUR |
| `price` | float | Bloomberg | Prix d'exécution |
| `quantity` | Int64 | Murex | Quantité d'instruments |
| `bid` | float | Bloomberg | Prix acheteur |
| `ask` | float | Bloomberg | Prix vendeur |
| `mid_price` | float | Bloomberg | (bid + ask) / 2 |
| `volume_j` | Int64 | Bloomberg | Volume journalier |
| `volatility_30d` | float | Bloomberg | Volatilité historique 30j (%) |
| `credit_rating` | category | Refinitiv | AAA … D |
| `default_flag` | Int64 | Refinitiv | 1 si défaut observé sous 90j |
| `sector` | string | Refinitiv | Secteur GICS |
| `country_risk` | float | Refinitiv | Score pays [0, 100] |
| `trader_id` | string | Murex | Identifiant interne du trader |

## Règles métier appliquées

Chaque correction du pipeline est justifiée par une règle métier, pas uniquement statistique. Les plus importantes :

- `trade_id` est unique dans tout le dataset (clé primaire).
- `settlement_date` >= `trade_date` (convention CSDR).
- `bid` < `ask` strict (fourchette non inversée).
- `mid_price` = (`bid` + `ask`) / 2 à 0,5 % près (tolérance resserrée vs 1 % par défaut).
- `price` doit se trouver dans [`bid` × 0,995, `ask` × 1,005] (slippage maximal).
- `notional_eur` > 0 (toute transaction standard a un notionnel positif).
- `asset_class` appartient à {equity, bond, derivative, fx}.
- `country_risk` dans [0, 100], `volatility_30d` dans [0,1, 200].
- `default_flag` binaire (0 ou 1).
- Un émetteur noté AAA/AA/A ne peut pas avoir `default_flag = 1` (contradiction de notation).

## Points de divergence avec la configuration par défaut

Quelques seuils ont été resserrés ou ajustés pour correspondre aux exigences BCBS 239 internes de QuantAxis (documentés dans `config.py`) :

| Paramètre | Valeur retenue | Justification |
|---|---|---|
| Tolérance `mid_price` | 0,5 % (vs 1 %) | Exigence de précision accrue sur le calcul d'exposition |
| Multiplicateur IQR | 2,0 (vs 1,5) | Moins agressif : préserver les valeurs extrêmes légitimes en période de stress |
| Winsorisation | p2 / p98 (vs p1 / p99) | Bornes plus larges, conserve plus de signal en queue de distribution |
| Seuil suppression colonne | 75 % NaN (vs 70 %) | Seuil un peu plus tolérant sur les colonnes faiblement peuplées |
| Contamination Isolation Forest | 3 % (vs 2 %) | Sensibilité accrue pour flagger plus de candidats à l'examen |
| Hachage PII | Blake2b-128 | Plus rapide que SHA-256, sortie plus compacte (16 octets vs 32) |

## Livrables de l'atelier

| # | Livrable | Fichier | Points |
|---|---|---|---|
| 1 | Rapport d'audit | `livrables/rapport_audit.docx` | 4 |
| 2 | Pipeline Python documenté | `cleansing_pipeline.py` | 10 |
| 3 | Suite de 14 validations | `quality_validation.py` | 3 |
| 4 | Note réglementaire BCBS 239 | `livrables/note_bcbs239.md` | 3 |
| B1 | Détection wash trading | `wash_detection.py` | +1 |
| B2 | Data drift | `drift_monitoring.py` | +1 |
| B3 | Impact ML | `ml_impact_study.py` | +1 |

## Références

- **BCBS 239** – Principes d'agrégation et de reporting des données de risque (Bank for International Settlements, 2013).
- **MAR** – Market Abuse Regulation, article 12 (Union européenne, Règlement 596/2014).
- **RGPD** – articles 4(1), 4(5), 5(1)(c) et 9 concernant la pseudonymisation et la minimisation des données.
- **CSDR** – Central Securities Depositories Regulation, conventions T+2 pour les actions.
