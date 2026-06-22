# Matière & concepts à maîtriser (FR)

> Carnet d'apprentissage du projet **iAlexMG**. Liste tout ce qu'il faut
> comprendre — pas seulement coder — pour mener l'analyse de l'aléa du Lotto 6/49.
> Légende : `[x]` vu/compris · `[ ]` à venir. Mémo personnel + support de narration.

---

## A. Programmation & outils

### Python
- [x] `@dataclass` (+ `frozen=True` immutable) et `@property` (valeur calculée)
- [x] Annotations de types, `list comprehension`, `pathlib.Path`
- [x] Modules `torch` (Phase 2, build **CPU**) ; piège Windows `KMP_DUPLICATE_LIB_OK=TRUE` avant import (dans `conftest.py`) ; conflit `setuptools` torch(<82)/sip(≥75.8.1) → épingler `>=75.8.1,<82`
- [x] `sklearn` : `StandardScaler` (fit train, transform train+test), `LogisticRegression`
- [x] `scipy.stats.wilcoxon` (test apparié non-paramétrique)

### pandas
- [x] `read_csv` (`parse_dates`, `names`, `header`) — et le piège « virgule dans la date »
- [x] Méthodes **non in-place** → toujours réaffecter (`df = ...`, `df[col] = ...`)
- [x] `groupby().size()`, `nunique(axis=1)`, `sort_values` + `reset_index(drop=True)`
- [x] Sélection de colonnes, `.dt` (composantes de date)
- [x] Export `to_parquet` / `to_excel`

### numpy
- [x] `np.sort(..., axis=1)`, `np.bincount`, vectorisation
- [x] `np.random.default_rng` (générateur moderne, `seed`), `argpartition`

### scipy.stats
- [x] `binom` (`pmf`/`cdf`/`sf`/`ppf`), `binomtest` (test exact, `proportion_ci`)
- [x] `chi2` (`sf`) — test du χ²
- [x] `geom` (géométrique), `hypergeom` (hypergéométrique), `norm` (z-test)

### matplotlib
- [x] `figure`/`axes`, `add_axes`, `fig.text`, `bar`, `axhline`, `axhspan`, `errorbar`, `stem`, `savefig(dpi)`
- [x] `rc_context` (style serif), `textwrap.fill`, gabarit « page de manuel » (Hyp/Dém/Rés/Concl)

### Outils & repro
- [x] git : `add`/`commit`/`push`, `.gitignore`, `rm --cached`, `filter-repo`, `--set-upstream`
- [x] conda (env dédié) ; `.gitkeep` (dossiers vides)
- [ ] Figer les dépendances (`environment.yml`) pour la reproductibilité

---

## B. Statistique — fondamentaux

- [x] **Processus de Bernoulli** : la brique commune (p = 6/49 par tirage)
- [x] Indépendance (entre tirages) vs **sans remise** (au sein d'un tirage)
- [x] **H0 / H1**, p-value, seuil α
- [x] Erreurs **type I** (faux positif, α) et **type II** (faux négatif, β)
- [x] **Puissance** = 1 − β ; biais minimal détectable (rétrécit en ~1/√N)
- [x] On ne **prouve** jamais H0 ; « absence de preuve ≠ preuve d'absence »
- [x] **Comparaisons multiples** & correction de **Bonferroni**
- [x] **Monte-Carlo** : construire une loi nulle empirique quand la théorie ne suffit pas
- [x] **Test de permutation** : loi nulle par remélange du temps (préserve la marge, détruit la structure temporelle) ; gère le chevauchement des fenêtres n-grammes là où un χ² naïf sur-déclare
- [x] **Convergence ≠ force de rappel** : la loi des grands nombres dilue la *proportion* (le dénominateur grossit), elle ne « rembourse » pas les *compteurs* → un motif/numéro en déficit n'est jamais « dû » (cœur du sophisme du joueur)
- [x] Intervalle de **confiance** vs intervalle **crédible** (bayésien) — affirmation directe sur θ « vu les données »

---

## C. La carte des lois (toutes dérivent de Bernoulli)

- [x] **Binomiale** — nombre d'apparitions d'un numéro sur N tirages
- [x] **χ²** (adéquation/uniformité) + correction population finie (moyenne nulle = n_balls − n_drawn)
- [x] **Géométrique** — écart entre deux apparitions (temps d'attente) ; propriété **sans mémoire**
- [x] **Hypergéométrique** — tirage sans remise (pairs/impairs, bas/haut)
- [x] **Distribution exacte de la somme** — comptage combinatoire des C(49,6) (DP sac à dos)
- [x] **Fréquences de blocs / n-grammes (test sériel)** — proba d'un motif de n bits sous i.i.d. = `p^a·(1−p)^b` ; généralise la binomiale (1 bit = fréquence) vers les longueurs croissantes
- [x] **Normale / z-test** — test ciblé sur une moyenne (penchant monotone)
- [x] **Beta-Bernoulli** — conjugué bayésien de la binomiale ; posterior analytique `Beta(α+k, β+N−k)`

---

## D. Tests statistiques — Phase 1

- [x] **T1** Test binomial exact par numéro + bande de confiance 95 %
- [x] **T1** χ² d'uniformité (naïf vs Monte-Carlo) + correction sans remise
- [x] **T1** Puissance & biais minimal détectable (ciblé vs global)
- [x] **T2** Distribution des **gaps** vs géométrique → **sophisme du joueur** (P(sort | âge))
- [x] **T3** **Main chaude** : P(sort | série de k apparitions) + IC + Bonferroni
- [x] **T4** **Indépendance** : test des **runs**, **ACF**, **Ljung-Box**, notion de « bruit blanc »
- [x] **T5** **Combinaisons** : somme (exacte), parité (hypergéométrique), z-test de la moyenne
- [x] **T6** Investigation d'anomalie : artefact de données vs effet réel (stabilité temporelle)

### Concepts cognitifs démontés
- [x] Cadre général : distinguer l'historique d'un hasard uniforme & indépendant
- [x] **Sophisme du joueur** (« il est dû ») — formalisé en cascade n-grammes (2.5) puis **réfuté empiriquement** : la règle « déficit ⇒ dû » dégrade la log-loss OOS
- [x] **Main chaude** (« il est en forme »)
- [x] **Mirage du sur-apprentissage** : un modèle puissant *semble* apprendre (in-sample sous le plancher) sans rien prédire dehors (OOS au plancher/au-dessus)

---

## E. ML / Deep Learning — Phase 2

- [x] **Features causales** : `gap`, `streak`, `rollfreq` (W=50), `cumfreq`, `number_value` (zéro fuite du futur, calcul strict < t) — *panel multi-hot (T−1)×49, cible y*
- [x] Normalisation (centrer/réduire **sur le train** seulement — sinon leakage)
- [x] **Baselines** : constant 6/49, fréquences apprises, régression logistique
- [x] **Métriques** : log-loss, Brier, hit@6, **plancher** = entropie de Bernoulli(6/49) ≈ 0,372
- [x] **Split temporel** (jamais de shuffle), seeds fixés, **test apparié** entre modèles
- [x] **MLP** (PyTorch `nn`, BCEWithLogits) + **importance par permutation**
- [x] **LSTM** (`nn.LSTM`, séquences multi-hot fenêtre L) ; **mirage in-sample** vs effondrement **out-of-sample** (courbes d'apprentissage par epoch)
- [x] Sur-apprentissage / généralisation (train sous le plancher, OOS au-dessus, écart qui se creuse)
- [x] **Bayésien** Beta-Bernoulli : posteriors par numéro + indépendance (IC crédible) ; corrélation hors-diag = mécanique pure (−1/48)
- [x] **Cascade binaire (n-grammes)** : diagnostic (blocs de n bits obs vs attendu, p par permutation) + prédicteur « déficit ⇒ dû » encodé en réversion `2·p0 − taux réalisé` (causal) → log-loss OOS qui **monte** avec n = sophisme du joueur réfuté empiriquement
- [ ] Synthèse : échelle de modèles vs plancher OOS

### Pourquoi ces métriques ? (justification des choix — 2.1)
- **Log-loss (entropie croisée binaire), base e** : c'est une **règle de score propre** — son espérance est minimisée *exactement* quand la proba prédite égale la vraie proba. Donc si l'aléa est vrai (p=6/49), **aucun modèle ne peut durablement passer sous le plancher** `H(6/49) ≈ 0,372 nats`. C'est notre juge incorruptible : « battre » le plancher OOS = leakage ou sur-apprentissage. On clippe les probas dans `[1e-15, 1−1e-15]` pour éviter `log(0) = −∞`.
- **Brier (MSE des probas)** : seconde règle de score propre, plus douce (quadratique) et bornée `[0,1]` ; sert de contre-vérification — si log-loss et Brier racontent la même histoire, le verdict est robuste.
- **hit@6** : métrique « métier » lisible pour la vidéo (combien de numéros bien classés par tirage). Référence hasard = `6 × 6/49 ≈ 0,735`. Un modèle utile devrait la dépasser nettement ; on observe qu'il ne le fait pas.
- **Pourquoi un plancher théorique du tout** : sans repère, un log-loss de 0,37 « semble bon ». Le plancher transforme un chiffre nu en **verdict** : 0,372 = « rien appris », et c'est *optimal* sous H0.
- **Test apparié (Wilcoxon signed-rank par tirage)** : les modèles voient les mêmes tirages (durs/faciles partagés) ; comparer les pertes **par tirage** annule cette variance commune → bien plus **puissant** que comparer deux moyennes globales. Non-paramétrique = pas d'hypothèse de normalité des pertes. Répond à « cet écart de log-loss est-il **réel** ou du bruit ? ».
- **Split temporel, pas de shuffle** : features cumulatives ⇒ mélanger ferait fuiter le futur dans le passé. Le seul protocole honnête = entraîner sur ≤2020, évaluer après.

---

## F. Données & méthodologie

- [x] Acquisition (scraping officiel), parsing, normalisation
- [x] Validation structurelle (bornes, distinction, doublons)
- [x] Complétude temporelle (détection de trous)
- [x] **Cross-validation** entre sources ; **cohérence interne** pour adjuger
- [x] Reproductibilité (pipeline en scripts, données régénérables)
- [ ] Rétro-ciblage Québec 49 via un seul objet de config
