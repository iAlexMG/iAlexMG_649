# Phase 1 — Tests statistiques d'aléa (rapport FR)

> Synthèse des six tests statistiques appliqués à l'historique officiel du Lotto
> 6/49 (4 377 tirages, 1982-2025). Objectif : déterminer si ces tirages sont
> **distinguables d'un processus purement aléatoire, uniforme et indépendant** —
> et, à défaut, **quantifier** à quel point on ne peut pas les distinguer.
>
> Principe de rigueur : on ne « prouve » jamais H0. On **échoue à la rejeter**, et
> l'on rapporte la **puissance** (quel biais aurait-on su détecter ?).
> Figures associées : `figures/fig02` à `figures/fig07`.

---

## Vue d'ensemble

| Test | Question populaire | Loi(s) clé(s) | Verdict |
|---|---|---|---|
| T1 | « Y a-t-il des numéros chanceux ? » | binomiale, χ² | uniforme |
| T2 | « Il est en retard, il est dû » | géométrique | faux |
| T3 | « Il est en avance, il continue » | binomiale | faux |
| T4 | « Il y a des cycles » | runs, ACF, Ljung-Box | bruit blanc |
| T5 | « Certaines combinaisons sortent plus » | hypergéométrique, somme exacte, z | léger penchant |
| T6 | L'anomalie de T5 est-elle exploitable ? | stabilité temporelle | non |

Toutes les probabilités de référence dérivent du même **processus de Bernoulli** :
sous H0, chaque numéro est présent à chaque tirage avec probabilité `p = 6/49 ≈ 0,1224`.

---

## Test 1 — Fréquences (binomiale · χ² · puissance)

**Question.** Certains numéros sortent-ils plus souvent que le hasard ne le prévoit ?

**Démarche.** Test binomial exact par numéro (compte ~ `Binomial(N, 6/49)`, espérance
E ≈ 536) avec bande de confiance à 95 % ; puis χ² d'uniformité global, dont la
p-value est obtenue par **Monte-Carlo** pour intégrer le tirage sans remise ; enfin
analyse de **puissance**.

**Résultats.** 4 numéros sur 49 sortent de la bande à 95 % (≈ 2-3 attendus par pur
hasard), et **aucun** n'est significatif après correction de Bonferroni. Le χ² vaut
**43,0**, exactement la moyenne attendue de la loi nulle corrigée (`n_balls − n_drawn
= 43`), avec une p Monte-Carlo de **0,49**. Le test ciblé détecterait un biais
**≥ ~12 %** sur un numéro.

**Conclusion.** Aucun « numéro chanceux ». Les fréquences sont indiscernables de
l'uniforme, et l'on exclut tout biais grossier. *(Figure 2.)*

---

## Test 2 — Écarts entre apparitions (mythe du numéro en retard)

**Question.** Un numéro « en retard » est-il plus susceptible de sortir ?

**Démarche.** On rassemble les **26 213 écarts** entre apparitions successives et on
les confronte à la loi **géométrique** (temps d'attente d'un processus de Bernoulli).
On estime ensuite directement `P(sort | absent depuis k tirages)`.

**Résultats.** Gap moyen observé **8,15** vs **8,17** théorique ; la loi géométrique
n'est pas rejetée (χ² p = **0,63**). `P(sort | âge)` reste **plate autour de 6/49**,
tous les intervalles de confiance contenant cette valeur, quel que soit l'âge.

**Conclusion.** La propriété **sans mémoire** est vérifiée : être « en retard » ne
change rien. Le mythe du numéro en retard est empiriquement faux. *(Figure 3.)*

---

## Test 3 — Le numéro « en avance »

**Question.** Un numéro sorti plusieurs fois d'affilée est-il « en avance » ?

**Démarche.** Pour chaque longueur de série k (1 à 4), test binomial exact de
`P(sort | série de k)` contre 6/49, avec IC 95 % et correction de Bonferroni.

**Résultats.** De k=1 à 4, les probabilités restent proches de 6/49 (0,12). La
série de 4 monte à 0,189 — mais sur **n = 37** seulement, avec un IC [0,08 ; 0,35]
qui contient 6/49 : du bruit. **Aucune** série n'est significative.

**Conclusion.** Une série de réussites ne prédit pas la suivante. Le mythe du numéro en avance est,
comme le mythe du numéro en retard, une illusion. *(Figure 4.)*

---

## Test 4 — Indépendance temporelle

**Question.** Un tirage influence-t-il les suivants (cycles, tendances) ?

**Démarche.** Sur deux séries dérivées (somme des 6 numéros, nombre de pairs par
tirage) : test des **runs** et **autocorrélation** agrégée sur 20 décalages
(**Ljung-Box**). Sous H0, ces séries sont du **bruit blanc**.

**Résultats.** Runs (somme) p = **0,56** ; Ljung-Box p = **0,30** (somme) et
**0,58** (parité). Sur 40 décalages, 1 seul dépasse la bande pour chaque série
(≈ 2 attendus).

**Conclusion.** Aucune structure temporelle : un tirage n'influence pas le suivant.
*(Figure 5.)*

---

## Test 5 — Propriétés des combinaisons

**Question.** La somme et la parité des tirages suivent-elles la théorie ?

**Démarche.** Comparaison à la **distribution exacte de la somme** (énumération des
`C(49,6)` combinaisons) et à la loi **hypergéométrique** de la parité (χ²) ; puis
**z-test ciblé sur la moyenne** de la somme.

**Résultats.** Parité conforme (χ² p = **0,60**) ; forme de la somme conforme
(χ² p = **0,065**). En revanche, le z-test révèle une moyenne de somme de **151,6**
contre 150 attendu, soit **z = 3,2 (p = 0,0012)** : un léger penchant vers les gros
numéros (numéro moyen **25,27** vs 25,00).

**Conclusion.** Les tests **omnibus** ne voient rien, mais le test **ciblé** détecte
un micro-penchant — illustration parfaite de « ciblé ≫ omnibus » pour un effet
monotone. Écart minuscule (~1 %), à investiguer. *(Figure 6.)*

---

## Test 6 — Investigation de l'anomalie

**Question.** Le penchant de T5 est-il un artefact, un fluke, ou un biais réel — et
est-il exploitable ?

**Démarche.** L'artefact de transcription est exclu (source officielle,
cross-validée en Phase 0). On teste la **stabilité** du penchant en découpant
l'historique en tranches de 5 ans (numéro moyen ± IC 95 %).

**Résultats.** 8 tranches sur 10 affichent un numéro moyen au-dessus de 25, mais une
seule est individuellement significative. Signature d'un effet **réel mais
minuscule** : invisible par tranche (puissance insuffisante), il n'émerge qu'en
agrégeant les ~26 000 numéros.

**Conclusion.** Qu'il s'agisse d'un infime biais ou d'une fluctuation, l'écart est
**non exploitable** : aucun numéro individuel ne dévie (Test 1), donc impossible
d'en tirer une prédiction. *(Figure 7.)*

---

## Conclusion générale

Sur les six tests, on **échoue à rejeter** l'hypothèse d'un tirage aléatoire,
uniforme et indépendant. Le seul écart détecté — un penchant de ~1 % vers les gros
numéros — est statistiquement réel uniquement grâce au très grand échantillon, mais
**pratiquement nul et non exploitable**. Grâce à l'analyse de puissance, on peut de
plus **exclure** tout biais grossier (≥ ~12 % par numéro).

Les deux croyances populaires sont démontées sur données réelles : le **mythe du
joueur** (« il est dû ») et la **mythe du numéro en avance** (« il est en avance ») sont tous deux
contredits par la propriété sans mémoire et l'absence d'autocorrélation.

**Verdict : le Lotto 6/49 est empiriquement indistinguable d'un pur hasard — et donc
imprévisible.** La Phase 2 (ML/DL) le confirmera d'une autre manière : même des
modèles entraînés ne battent pas le plancher théorique hors échantillon.

---

## Annexe — Code & figures

```text
src/stats/frequencies.py     # T1 : binomiale, χ², puissance
src/stats/gaps.py            # T2 : gaps géométriques, P(sort|âge)
src/stats/streaks.py         # T3 : mythe du numéro en avance
src/stats/independence.py    # T4 : runs, ACF, Ljung-Box
src/stats/combinations.py    # T5 : somme exacte, parité hypergéométrique, z-test
src/stats/investigation.py   # T6 : stabilité temporelle
src/stats/plotting.py        # figures fig02..fig07
reports/quiz_FR.md           # quiz & réponses (concepts)
```

*Source des données : résultats officiels de Loto-Québec (cf. rapport de Phase 0).*
