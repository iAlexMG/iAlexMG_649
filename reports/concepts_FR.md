# Matière & concepts à maîtriser (FR)

> Carnet d'apprentissage du projet **iAlexMG**. Liste tout ce qu'il faut
> comprendre — pas seulement coder — pour mener l'analyse de l'aléa du Lotto 6/49.
> Légende : `[x]` vu/compris · `[ ]` à venir. Mémo personnel + support de narration.

---

## A. Programmation & outils

### Python
- [x] `@dataclass` (+ `frozen=True` immutable) et `@property` (valeur calculée)
- [x] Annotations de types, `list comprehension`, `pathlib.Path`
- [ ] Modules `torch` (Phase 2) ; piège Windows `KMP_DUPLICATE_LIB_OK=TRUE` avant import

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
- [ ] Intervalle de **confiance** vs intervalle **crédible** (bayésien)

---

## C. La carte des lois (toutes dérivent de Bernoulli)

- [x] **Binomiale** — nombre d'apparitions d'un numéro sur N tirages
- [x] **χ²** (adéquation/uniformité) + correction population finie (moyenne nulle = n_balls − n_drawn)
- [x] **Géométrique** — écart entre deux apparitions (temps d'attente) ; propriété **sans mémoire**
- [x] **Hypergéométrique** — tirage sans remise (pairs/impairs, bas/haut)
- [x] **Distribution exacte de la somme** — comptage combinatoire des C(49,6) (DP sac à dos)
- [x] **Normale / z-test** — test ciblé sur une moyenne (penchant monotone)
- [ ] **Beta-Bernoulli** — conjugué bayésien de la binomiale (Phase 2.4)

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
- [x] **Sophisme du joueur** (« il est dû »)
- [x] **Main chaude** (« il est en forme »)

---

## E. ML / Deep Learning — Phase 2

- [ ] **Features causales** : `gap`, `streak`, `rollfreq_W`, `cumfreq`, `number_value` (zéro fuite du futur)
- [ ] Normalisation (centrer/réduire **sur le train**)
- [ ] **Baselines** : constant 6/49, fréquences, régression logistique
- [ ] **Métriques** : log-loss, Brier, hit@6, **plancher** = entropie de Bernoulli(6/49) ≈ 0,372
- [ ] **Split temporel** (jamais de shuffle), seeds fixés, **test apparié** entre modèles
- [ ] **MLP** (PyTorch `nn`) + **importance par permutation**
- [ ] **LSTM** sur séquences multi-hot ; **mirage in-sample** vs effondrement **out-of-sample**
- [ ] Sur-apprentissage / généralisation
- [ ] **Bayésien** Beta-Bernoulli : posteriors par numéro + indépendance (IC crédible)
- [ ] Synthèse : échelle de modèles vs plancher OOS

---

## F. Données & méthodologie

- [x] Acquisition (scraping officiel), parsing, normalisation
- [x] Validation structurelle (bornes, distinction, doublons)
- [x] Complétude temporelle (détection de trous)
- [x] **Cross-validation** entre sources ; **cohérence interne** pour adjuger
- [x] Reproductibilité (pipeline en scripts, données régénérables)
- [ ] Rétro-ciblage Québec 49 via un seul objet de config
