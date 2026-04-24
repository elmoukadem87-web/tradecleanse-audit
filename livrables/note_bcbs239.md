# Note réglementaire – Conformité BCBS 239
**Destinataire :** Risk Officer, QuantAxis Capital
**Rédacteur :** Imane EL MOUKADEM – Data Engineering
**Date :** 23/04/2026
**Référence :** BCBS 239 / CSDR / RGPD
**Objet :** Certification de qualité du dataset `tradecleanse_clean`

---

## 1. Contexte

La Direction des Risques a demandé une certification formelle du dataset consolidé qui alimentera le modèle interne de risque de contrepartie. Cette note présente les choix méthodologiques retenus face aux quatre principes BCBS 239 couverts (2, 3, 6 et 8) et positionne les résultats par rapport aux seuils d'acceptabilité définis lors du kickoff.

Le dataset nettoyé compte **8 750 transactions** (vs 8 950 brutes), portées par 47 contreparties sur 180 jours calendaires. Le Data Quality Score final atteint **100,0 / 100** après pipeline ; les **14 expectations** de validation passent toutes. Les valeurs chiffrées en italique ci-dessous proviennent du rapport généré par `quality_validation.py` et du fichier `data/ge_validation_report.csv`.

---

## 2. Principe 2 – Exactitude et intégrité

**Engagement BCBS 239.** « Les données de risque devraient être agrégées de manière exacte, fiable et ponctuelle. Les données devraient être rapprochées avec les sources et corroborées par des contrôles. »

**Mesures appliquées.**
- Chaque règle de correction est adossée à une justification métier explicite (voir `cleansing_pipeline.py`, étapes 5 et 6) et non à une heuristique purement statistique.
- La cohérence inter-colonnes est recalculée à chaque passe : `mid_price = (bid + ask) / 2` avec une tolérance resserrée à **0,5 %** (vs 1 % par défaut). Toute déviation supérieure déclenche un recalcul au lieu de conserver la valeur fournie par Bloomberg.
- Les `trade_id` dupliqués sont résolus par conservation du plus récent amendement (`sort_values(["trade_id", "trade_date"], ascending=[True, False])`), en cohérence avec la logique back-office Murex.
- Un `asset_class` hors référentiel est converti en NaN plutôt que préservé : garder une valeur inconnue rendrait inapplicable la pondération prudentielle bâloise.

**Résultat.** E01 (unicité `trade_id`) : PASS – 8 750 valeurs uniques. E04 (`bid < ask`) : PASS. E06 (`mid_price` cohérent) : PASS. E08 (notation IG incompatible avec défaut) : PASS.

---

## 3. Principe 3 – Complétude

**Engagement BCBS 239.** « Une banque devrait être capable de capturer et d'agréger toutes les données significatives de risque au sein du groupe. Les données doivent être disponibles par ligne métier, entité juridique, classe d'actifs, etc. »

**Mesures appliquées.**
- Stratégie d'imputation différenciée par nature de la donnée (`cleansing_pipeline.py`, étape 8) : médiane pour les numériques, mode pour les catégorielles, **calcul T+2 ouvré** pour les `settlement_date` manquantes, traitement spécifique du `credit_rating` (imputation à « d » si `default_flag = 1`, à « nr » – *not rated* – sinon).
- Un flag `<col>_was_missing` est systématiquement ajouté à chaque colonne imputée, préservant la traçabilité pour les audits futurs.
- Les colonnes avec plus de **75 %** de valeurs manquantes sont supprimées (aucune dans ce dataset) : au-delà du seuil, l'imputation inventerait plus qu'elle ne corrigerait.
- Les lignes sans `trade_id` sont retirées du périmètre ; l'identifiant primaire ne peut pas être reconstruit.

**Résultat.** E02 (colonnes obligatoires non nulles) : PASS. E13 (complétude globale > 90 %) : PASS à **100 %**.

---

## 4. Principe 6 – Adaptabilité

**Engagement BCBS 239.** « Les capacités d'agrégation de données de risque d'une banque devraient être assez flexibles pour répondre à un large éventail de demandes de reporting, y compris des demandes ad hoc en cas de stress. »

**Mesures appliquées.**
- Pipeline orchestré par la classe `CleansingPipeline` (10 étapes indépendantes). Chaque étape reçoit et renvoie un `DataFrame` – l'ajout ou le retrait d'une étape se fait sans effet de bord sur les autres.
- Paramètres sensibles (tolérances, seuils, multiplicateurs IQR, contamination Isolation Forest) centralisés dans `config.py`. Un scénario de stress peut être rejoué en modifiant uniquement ce fichier.
- Deux bonus associés répondent à des demandes ad hoc typiques d'un Risk Officer : détection de wash trading (`wash_detection.py`) et monitoring de drift statistique (`drift_monitoring.py`).
- Logging unifié (`utils.setup_logger`) vers fichier et console : chaque exécution est rejouable et l'historique est conservé.

**Résultat.** La reconfiguration d'un seuil métier ou l'ajout d'une règle ne nécessite pas de refactor structurel. Le rapport drift identifie 0 variable en drift significatif sur la période (*cf.* `data/drift_report.csv`), confirmant la stabilité du régime de marché sur les 180 jours couverts.

---

## 5. Principe 8 – Exactitude du reporting

**Engagement BCBS 239.** « Les rapports de gestion de risques devraient être exacts et transmettre l'information de manière précise. Les rapports devraient être rapprochés et validés. »

**Mesures appliquées.**
- Suite de **14 expectations** (`quality_validation.py`) vérifiant les invariants structurels et métier : unicité, bornes, cohérence inter-colonnes, format ISIN (ISO 6166), absence de PII en clair. Le rapport produit (`data/ge_validation_report.csv`) est exploitable par un outil tiers.
- Export tabulaire de chaque rapport (`data/*.csv`) en plus des logs, pour consommation par des outils BI ou intégration dans un tableau de bord de gouvernance.
- Visualisations reproductibles : dashboard 2×2 de profiling, boxplots outliers, dashboard de drift KS, courbes ROC comparatives (`outputs/*.png`).
- Pseudonymisation RGPD (article 4(5)) : `counterparty_name`, `trader_id` et `counterparty_id` sont hachés en **Blake2b-128 avec salt lu depuis l'environnement**. Aucune valeur en clair ne subsiste dans le dataset nettoyé – vérifié par E14.

**Résultat.** Score : **14/14 expectations PASS**. DQS final : **100,0 / 100**.

---

## 6. Points d'attention résiduels

1. **Salt de hachage.** Le salt par défaut `__dev_default_salt__` doit impérativement être remplacé en production par une valeur longue et aléatoire définie via `TRADECLEANSE_SALT`. Un salt faible ouvrirait la porte à une attaque par dictionnaire sur la liste finie des `trader_id`.
2. **Calendrier de règlement.** Le recalcul T+2 utilisé lorsque `settlement_date` est manquant s'appuie sur `pd.offsets.BusinessDay(2)`, qui ignore les jours fériés spécifiques à chaque place. Un passage à `pandas_market_calendars` serait préférable pour un usage production multi-juridiction.
3. **Anomalies multivariées.** Les 227 lignes flagguées par Isolation Forest (colonne `is_anomaly_multivariate = 1`, contamination 3 %) sont conservées dans le dataset mais doivent faire l'objet d'une revue par le Compliance Officer avant utilisation des statistiques agrégées associées.
4. **Wash trading.** 27 paires suspectes ont été identifiées (article 12 MAR), concentrées sur **un seul trader** et **un seul ISIN** (`FR0000000042`). Cette concentration suggère un cas d'école et non un pattern diffus, mais justifie une investigation formelle.
5. **Performance ML.** La comparaison RandomForest `df_raw` vs `df_clean` montre un delta AUC marginal (≈ -0,005) dû à l'imputation médiane appliquée également sur `df_raw` pour permettre la comparaison. L'intégration des features `_was_missing` et `is_anomaly_multivariate` dans un prochain cycle est recommandée.

---

## 7. Recommandation finale

**Le dataset `tradecleanse_clean` est certifié conforme aux principes BCBS 239 couverts par cet atelier et peut être utilisé en entrée du modèle interne de risque de contrepartie**, sous réserve du remplacement du salt par défaut en production et de la revue des anomalies multivariées signalées.

---

*Annexes disponibles dans le dépôt :*
- `livrables/rapport_audit.docx` – rapport d'audit détaillé
- `data/ge_validation_report.csv` – détail des 14 expectations
- `data/wash_trading_suspects.csv` – paires MAR Art. 12
- `data/drift_report.csv` – test KS par variable
- `data/model_comparison.csv` – métriques ML comparatives
- `outputs/*.png` – dashboards graphiques
