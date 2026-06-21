# Phase 0 — Chargement & validation des données (rapport FR)

> Rapport de validation du jeu de données Lotto 6/49 utilisé dans le projet
> **iAlexMG**. Il documente la provenance des données, les contrôles d'intégrité,
> l'analyse de complétude et l'enquête de cross-validation qui nous a fait passer
> d'une source publique imparfaite à la source officielle.
>
> Figure associée : [`figures/fig01_validation_donnees.png`](../figures/fig01_validation_donnees.png).
> Données finales : `archive/lotto_649_official_loto_quebec_1982_2025.csv` (source brute),
> `data/processed/lotto_649.parquet` / `.xlsx` (données traitées, régénérables).

---

## 1. Objectif

Avant d'analyser le hasard des tirages (Phases 1 et 2), on doit garantir que les
données sont **dignes de confiance** : valeurs valides, et historique complet. Un
jeu de données troué ou erroné fausserait notamment les tests temporels (écarts,
séries, autocorrélation). Cette phase établit donc une **fondation vérifiée**.

---

## 2. Source des données — un parcours en deux temps

### 2.1 Point de départ : un jeu Kaggle

Le projet est d'abord parti d'un jeu de données public : *« Lotto 6/49 Historical
Dataset (1982-2025) »* par **markkruger** (Kaggle, licence **MIT**), soit
**3 622 tirages**. Son chargement a réservé deux pièges instructifs :

- 🪤 **Virgule dans la date non protégée.** Les dates au format « June 12, 1982 »
  contiennent une virgule ; non entourées de guillemets, elles étaient découpées
  par le séparateur CSV en deux champs. pandas, voyant une colonne de trop, prenait
  le premier champ comme index → l'année se retrouvait dans la colonne `Date`. La
  bonne solution : lire **9 colonnes explicites** (`names=`), puis reconstruire la
  date à partir de ses deux morceaux.
- 🪤 **Directive de format.** Les mois sont des **noms** (`June`) → il faut `%B`
  (et non `%m`, qui attend un mois numérique), et un format qui reproduit
  exactement les séparateurs de la chaîne.

### 2.2 Anomalies révélées — et bascule vers la source officielle

Le dénombrement des tirages par année a révélé que ce jeu « complet » était en
réalité **lacunaire** : très peu de tirages avant 1986, et un **effondrement** sur
2021-2025 (28 à 50 tirages/an au lieu de ~104). De plus, une comparaison avec un
relevé manuel a mis en évidence quelques **valeurs erronées**.

**Décision :** considérant ces lacunes, nous avons retenu les données de
**Loto-Québec**, officielles et donc exactes par défaut, en les extrayant
directement à la source (site officiel), **année par année**. Résultat :
**4 377 tirages**, du **12 juin 1982** au **31 décembre 2025**.

Subtilités techniques gérées lors de l'extraction :

- **Tirage « Boule d'or » écarté.** Depuis 2022, chaque date publie aussi un tirage
  « Boule d'or » (un code de type `09377227-01`) qui **ne relève pas du 6/49** ; on
  ne conserve que « le tirage classique » (6 numéros + complémentaire).
- **HTML hétérogène.** Le balisage varie selon les années (classe `numerosGangnants`
  avec faute jusqu'à ~2023, puis `numerosGagnants` ; attributs avec/sans guillemets ;
  balise `</span>` malformée en 2025). Le parseur a été rendu **tolérant** pour
  couvrir toutes les années.

---

## 3. Contrôles structurels

Contrôles automatiques (`src/acquisition/validate.py`) sur les 4 377 tirages
officiels — **tous conformes** :

| Contrôle | Résultat |
|---|---|
| Nombre de tirages | **4 377** |
| Numéros dans `[1, 49]` (6 principaux + boni) | **conforme** |
| 6 numéros principaux distincts par tirage | **conforme** |
| Dates dupliquées | **0** |
| Plage temporelle | 1982-06-12 → 2025-12-31 |

La **Figure 1b** confirme visuellement que les **49 boules apparaissent toutes**,
sans valeur hors bornes (couverture de l'espace des numéros).

---

## 4. Complétude temporelle

Le dénombrement des tirages par année (**Figure 1a**) montre :

- une **montée en cadence** initiale (1982-1985 : d'un tirage hebdomadaire vers
  deux par semaine) ;
- une **stabilisation à ~104 tirages/an dès 1986**, **sans aucun creux** jusqu'en
  2025.

🪤 **Mythe corrigé.** On lit souvent que le passage au tirage bi-hebdomadaire date
de 1995 ; les données officielles le situent **vers 1986**. À noter : le jeu Kaggle
laissait croire à une transition en *1989* — un **artefact** de ses tirages
manquants, et non la réalité.

Conséquence méthodologique : la couverture étant **complète après 1986**, les
analyses temporelles des phases suivantes **ne seront pas faussées** par des trous
artificiels (aucune restriction de période n'est nécessaire, contrairement à ce
qu'aurait imposé le jeu Kaggle).

---

## 5. Cross-validation et enquête sur une anomalie

La comparaison de **trois sources** (officielle, Kaggle, relevé manuel) a été à la
fois une validation et une découverte.

### 5.1 Officiel vs Kaggle

Sur **3 621 dates communes**, **3 612 sont identiques** (≈ **99,8 %**). Les
**9 écarts** restants correspondent à des **erreurs de Kaggle** (la source
officielle fait foi). La **Figure 1a** rend ces lacunes visibles : la courbe Kaggle
(orange) plonge sous les barres officielles avant 1986 et après 2020.

### 5.2 Un bug attrapé par cohérence interne

Le relevé manuel (un classeur de 42 onglets, un par année) présentait **214
discordances** avec Kaggle, **concentrées sur 1998 et 1999** (≈ 100 % de ces deux
années). Plutôt que de trancher à l'aveugle, un **test de cohérence interne** a
révélé le coupable :

- l'onglet **1998** du relevé manuel partageait **104 tirages sur 105** avec son
  onglet **1997** (la même combinaison apparaissait à deux dates différentes) ;
- or un tirage de loterie est **unique** (1 chance sur C(49,6) ≈ 14 millions) :
  104 répétitions sont **structurellement impossibles** par hasard ;
- côté Kaggle comme côté officiel : **0 doublon interne**.

**Conclusion :** les onglets 1998-1999 du relevé manuel étaient **décalés d'un an**
(copie de l'année précédente). La source officielle a ensuite **confirmé** que les
valeurs Kaggle 1998 étaient les bonnes (ex. 1998-01-03 identique des deux côtés).

> 🎯 Leçon retenue : face à des sources qui se contredisent, on cherche d'abord une
> **incohérence interne** — une source qui se contredit elle-même est fautive, sans
> même recourir à une référence externe.

---

## 6. Conclusion

Au terme de ces contrôles, le jeu de données officiel se révèle **complet,
cohérent et corroboré** par une source indépendante : c'est la base la plus fiable
à notre disposition (**4 377 tirages, 1982-2025**). Les valeurs sont valides, les
six numéros toujours distincts, aucune date n'est dupliquée, et la couverture est
sans trou après 1986.

➡️ Les données sont **prêtes** pour le cœur du projet : les **tests statistiques
d'aléa (Phase 1)**, puis les **modèles ML/DL (Phase 2)**, dont l'objectif est de
déterminer si ces tirages se distinguent — ou non — d'un pur hasard.

---

## Annexe — Reproductibilité

```text
archive/lotto_649_official_loto_quebec_1982_2025.csv   # source brute officielle (versionnee)
archive/lotto_649_Kraggle.csv                          # jeu Kaggle (conserve pour reference/cross-val)
data/processed/lotto_649.parquet / .xlsx               # donnees traitees (gitignorees, regenerables)
src/acquisition/loader.py                              # chargement + normalisation
src/acquisition/validate.py                            # controles structurels
src/acquisition/export.py                              # export parquet + xlsx
src/stats/plotting.py                                  # Figure 1 (validation)
```

Sources : résultats officiels de **Loto-Québec** (source de vérité) ; jeu Kaggle
« Lotto 6/49 Historical Dataset » par *markkruger* (licence MIT), conservé pour la
cross-validation. *En cas de disparité entre les résultats présentés et la liste
officielle de Loto-Québec, cette dernière a priorité.*
