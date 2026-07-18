# Concepts & matière du projet iAlexMG — référence détaillée (FR)

> **Rôle de ce document.** Carte complète et explicite de **toutes** les notions
> mobilisées par le projet iAlexMG (analyse de l'aléa du Lotto 6/49). Ce n'est plus
> un simple journal d'avancement : c'est la **référence-source** à partir de laquelle
> sont rédigés les **documents formatifs avancés** (un par concept ou par thème).
>
> **Format des fiches.** Chaque concept suit le même gabarit, pour qu'un rédacteur
> (humain ou IA) puisse produire un document approfondi sans deviner le périmètre :
> - **Déf.** — définition rigoureuse et concise.
> - **Intuition.** — l'image mentale, l'analogie, le « pourquoi ça marche ».
> - **Projet.** — où et comment ce concept sert dans iAlexMG (test, modèle, figure).
> - **Approfondir.** — ce qu'un document formatif *avancé* doit couvrir (dérivations,
>   pièges, variantes, démonstrations).
> - **Prérequis →** — concepts à maîtriser avant celui-ci.
>
> **Niveau** : `(base)` socle · `(inter)` intermédiaire · `(avancé)` exigeant.
> **Convention d'écriture future** : tout nouveau concept est ajouté sous ce gabarit,
> jamais en une ligne.

---

## 0. Fondations probabilistes

### 0.1 Processus de Bernoulli `(base)`
**Déf.** Suite d'épreuves indépendantes à deux issues (succès/échec), chacune de
probabilité de succès `p` constante. Ici : à chaque tirage, un numéro donné « sort »
(succès, `p = 6/49`) ou non.
**Intuition.** La brique élémentaire de tout le projet : une pièce truquée à `p = 6/49`
qu'on relance à chaque tirage, sans mémoire.
**Projet.** Modèle nul commun à *tous* les tests : binomiale, géométrique, plancher
d'entropie, posteriors bayésiens en dérivent.
**Approfondir.** Hypothèses (indépendance, stationnarité de `p`) ; ce qui les
violerait ; lien formel avec les lois dérivées.
**Prérequis →** notion de probabilité, indépendance.

### 0.2 Probabilité d'un numéro à un tirage : `p = 6/49` `(base)`
**Déf.** La probabilité qu'un numéro précis figure parmi les 6 tirés sur 49 vaut
`6/49 ≈ 0,1224`. Démonstration : `C(48,5)/C(49,6) = 6/49`, ou `6 × 1/49` par symétrie
des positions.
**Intuition.** 6 places offertes, 49 candidats équiprobables → chaque numéro décroche
6 chances sur 49.
**Projet.** Constante pivot (`single_draw_probability` dans `config.py`), retargetable
pour un autre jeu.
**Approfondir.** Pourquoi `1/49` et non `1/48` à la 2ᵉ position (espérance par
linéarité) ; généralisation `n_drawn/n_balls`.
**Prérequis →** 0.1, dénombrement (combinaisons).

### 0.3 Indépendance entre tirages vs tirage sans remise `(inter)`
**Déf.** Deux régimes distincts : **entre** tirages successifs, indépendance totale
(aucune mémoire) ; **au sein** d'un tirage, tirage **sans remise** (les 6 numéros sont
distincts, donc dépendants entre eux).
**Intuition.** L'urne est « réinitialisée » à chaque tirage, mais à l'intérieur d'un
tirage on ne remet pas la boule.
**Projet.** Distingue ce qui relève de la binomiale (entre tirages, un numéro) de
l'hypergéométrique (au sein d'un tirage, parité) ; explique la corrélation mécanique
`−1/48` entre numéros.
**Approfondir.** Conséquences sur variance et corrélations ; pourquoi la binomiale
reste valide pour *un* numéro suivi dans le temps.
**Prérequis →** 0.1, 0.2.

### 0.4 Espérance, variance, écart-type `(base)`
**Déf.** Moments d'une variable aléatoire : `E[X]` (centre), `Var(X)` (dispersion),
`σ = √Var`. Pour une binomiale : `E = Np`, `Var = Np(1−p)`.
**Intuition.** Où se situe le « normal » et de combien on s'en écarte typiquement.
**Projet.** Construit les bandes de confiance (T1), les comptes attendus (χ²), les
z-scores (T5).
**Approfondir.** Linéarité de l'espérance ; additivité de la variance sous
indépendance ; passage à l'écart-type relatif en `1/√N`.
**Prérequis →** 0.1.

---

## 1. La carte des lois de probabilité (toutes issues de Bernoulli)

### 1.1 Loi binomiale `(base)`
**Déf.** Nombre de succès sur `N` épreuves de Bernoulli i.i.d. : `X ~ Bin(N, p)`,
`P(X=k) = C(N,k) p^k (1−p)^{N−k}`.
**Intuition.** « Combien de fois sur N ? » — on fixe le nombre d'essais, on compte les
succès.
**Projet.** Test 1 (fréquence d'un numéro sur N tirages), bandes de confiance,
référence des séries (T3).
**Approfondir.** Dérivation, moments, approximation normale et ses limites, test
binomial exact vs asymptotique.
**Prérequis →** 0.1, 0.2, dénombrement.

### 1.2 Loi géométrique `(inter)`
**Déf.** Nombre d'épreuves jusqu'au premier succès d'un Bernoulli : `P(T=k) =
(1−p)^{k−1} p`, espérance `1/p`.
**Intuition.** « Combien de temps à attendre ? » — l'autre face de la binomiale (temps
d'attente au lieu de comptage).
**Projet.** Test 2 : distribution des **gaps** entre deux sorties d'un numéro ; support
de la démonstration du mythe du numéro en retard.
**Approfondir.** **Propriété sans mémoire** `P(T>m+n | T>m)=P(T>n)` et sa preuve ;
pourquoi elle réfute « il est dû ».
**Prérequis →** 0.1, 1.1.

### 1.3 Loi hypergéométrique `(inter)`
**Déf.** Nombre de succès dans un tirage **sans remise** de `n` éléments parmi une
population finie contenant `K` succès : modélise « combien de pairs parmi 6 tirés sur
49 ».
**Intuition.** Comme la binomiale, mais le stock s'épuise à chaque pioche → `p` change.
**Projet.** Test 5 : loi exacte du nombre de numéros pairs par tirage.
**Approfondir.** Pourquoi pas la binomiale ici ; convergence vers la binomiale quand la
population est grande ; moments.
**Prérequis →** 0.3, 1.1.

### 1.4 Loi normale & z-test `(inter)`
**Déf.** Loi en cloche, limite de sommes de variables indépendantes (théorème central
limite). Le **z-test** compare une moyenne observée à une moyenne théorique en unités
d'écart-type.
**Intuition.** Tout signal *directionnel* (penchant haut/bas) se concentre dans la
moyenne → un seul nombre à tester.
**Projet.** Test 5 : z-test sur la moyenne de la somme des 6 numéros (détecte le léger
penchant vers les gros numéros, z≈3,2).
**Approfondir.** TCL et conditions ; pourquoi un test ciblé (moyenne) bat un χ²
omnibus pour un effet monotone.
**Prérequis →** 0.4, 1.1.

### 1.5 Distribution exacte de la somme `(avancé)`
**Déf.** Loi exacte de la somme des 6 numéros, obtenue par **comptage combinatoire** de
toutes les `C(49,6)` combinaisons (programmation dynamique type sac à dos).
**Intuition.** Plutôt qu'approximer, on énumère : pmf exacte, fiable jusque dans les
queues.
**Projet.** Test 5 : référence exacte pour la forme de la distribution des sommes.
**Approfondir.** L'algorithme DP (fonction génératrice / convolution) ; pourquoi
l'exact bat la normale dans les queues.
**Prérequis →** dénombrement, 1.4.

### 1.6 Loi Beta & conjugaison Beta-Bernoulli `(avancé)`
**Déf.** La Beta(α,β) est une loi sur `[0,1]`, **conjuguée** du Bernoulli/binomial :
a priori Beta + données Bernoulli → posterior `Beta(α+k, β+N−k)`, analytique.
**Intuition.** On met une croyance sur `p` ; les données la mettent à jour par une
simple addition de compteurs.
**Projet.** Étape 2.4 : posteriors par numéro, intervalles crédibles à 95 %.
**Approfondir.** Démonstration de la conjugaison ; rôle de l'a priori (Beta(1,1)
uniforme vs informatif) ; pourquoi l'a priori est « noyé » à grand N.
**Prérequis →** 1.1, 3.1.

### 1.7 Fréquences de blocs / n-grammes (test sériel) `(avancé)`
**Déf.** Probabilité d'un motif de `n` bits dans une séquence binaire i.i.d. :
`p^a (1−p)^b` (a = nb de 1, b = nb de 0). Généralise la binomiale (1 bit = fréquence).
**Intuition.** On ne regarde plus un bit isolé mais des **motifs** de longueur
croissante → détecte une structure temporelle si elle existe.
**Projet.** Étape 2.5 (cascade binaire) : diagnostic observé vs attendu par motif.
**Approfondir.** Tests NIST (block frequency, serial, approximate entropy) ; pourquoi
les fenêtres chevauchantes brisent l'indépendance des comptes.
**Prérequis →** 0.1, 1.1, 2.10.

---

## 2. Inférence fréquentiste

### 2.1 Hypothèse nulle H0 / alternative H1 `(base)`
**Déf.** H0 = modèle de référence (« tirage uniforme et indépendant ») ; H1 = sa
négation. On ne **prouve** jamais H0 : on la **rejette** ou on **échoue à la rejeter**.
**Intuition.** Procès de l'aléa : H0 est présumée vraie jusqu'à preuve (statistique) du
contraire.
**Projet.** Cadre de tous les tests ; énoncée explicitement avant chaque étape (quiz).
**Approfondir.** Asymétrie H0/H1 ; H1 composite ; pourquoi « absence de preuve ≠ preuve
d'absence ».
**Prérequis →** 0.1.

### 2.2 p-value & seuil α `(base)`
**Déf.** La p-value = probabilité d'observer un écart au moins aussi extrême que celui
mesuré, **si H0 est vraie**. On rejette si `p < α` (souvent 0,05).
**Intuition.** « À quel point mes données seraient-elles surprenantes sous le pur
hasard ? »
**Projet.** Décision de tous les tests ; α corrigé pour comparaisons multiples.
**Approfondir.** Ce que la p-value **n'est pas** (proba que H0 soit vraie) ; p-hacking ;
distribution uniforme de la p sous H0.
**Prérequis →** 2.1.

### 2.3 Erreurs de type I et II `(inter)`
**Déf.** Type I = rejeter H0 vraie (faux positif, proba α) ; type II = ne pas rejeter
H0 fausse (faux négatif, proba β).
**Intuition.** Crier au loup à tort (I) vs rater un vrai loup (II).
**Projet.** Cadre la puissance ; justifie Bonferroni (contrôle des type I cumulés).
**Approfondir.** Arbitrage α↔β ; effet de la taille d'échantillon ; courbes ROC.
**Prérequis →** 2.1, 2.2.

### 2.4 Puissance & biais minimal détectable `(avancé)`
**Déf.** Puissance = `1 − β` = P(rejeter H0 | H1 vraie). Le **biais minimal détectable**
décroît en ~`1/√N`.
**Intuition.** La sensibilité du test : « quel effet aurais-je su voir ? » — crucial
quand on **ne rejette pas** (un non-rejet sans puissance est muet).
**Projet.** Test 1 : on exclut les biais grossiers (« j'aurais détecté un biais ≥ X % »).
**Approfondir.** Calcul de puissance ; ciblé (binomial) vs omnibus (χ²) ; rôle de la
taille d'effet.
**Prérequis →** 2.3.

### 2.5 Comparaisons multiples & correction de Bonferroni `(inter)`
**Déf.** Tester `m` hypothèses gonfle le risque de faux positif ; Bonferroni ramène le
seuil à `α/m`.
**Intuition.** Sur 49 numéros, ~2-3 sortiront « hors bande » à 95 % par pur hasard — il
faut en tenir compte.
**Projet.** Tests 1 et 3 (par numéro, par longueur de série).
**Approfondir.** Conservatisme de Bonferroni ; alternatives (Holm, FDR/Benjamini-
Hochberg).
**Prérequis →** 2.2, 2.3.

### 2.6 Test du χ² d'adéquation `(inter)`
**Déf.** Compare des comptes observés à des comptes attendus sous H0 :
`X² = Σ (O−E)²/E`, comparé à une loi du χ².
**Intuition.** Test **omnibus** : « la forme globale colle-t-elle ? », au prix d'une
puissance diluée sur de nombreuses cellules.
**Projet.** Test 1 (uniformité des 49 numéros), Test 5 (forme de la somme, parité).
**Approfondir.** Degrés de liberté ; correction population finie (moyenne nulle =
`n_balls − n_drawn`) ; omnibus vs ciblé.
**Prérequis →** 0.4, 2.2.

### 2.7 Intervalle de confiance `(inter)`
**Déf.** Intervalle construit pour contenir le vrai paramètre dans `95 %` des
**répétitions** de l'expérience. Affirmation sur la *procédure*, pas sur *ce* paramètre.
**Intuition.** « 95 % des intervalles ainsi fabriqués captureraient la vérité » — pas
« 95 % de chance que la vérité soit ici ».
**Projet.** Bandes de T1/T2/T3 ; à opposer à l'intervalle crédible bayésien (3.3).
**Approfondir.** Interprétation fréquentiste stricte ; méthodes (Wald, Clopper-Pearson
exact) ; confusion fréquente avec le crédible.
**Prérequis →** 0.4, 2.1.

### 2.8 Monte-Carlo (loi nulle empirique) `(inter)`
**Déf.** Quand la loi nulle théorique est intraitable, on la **simule** : on génère
des jeux de données sous H0 et on en déduit la distribution de la statistique.
**Intuition.** Si je ne sais pas calculer, je rejoue le hasard des milliers de fois.
**Projet.** Test 1 : p-value du χ² par Monte-Carlo pour intégrer le tirage sans remise.
**Approfondir.** Erreur de Monte-Carlo en `1/√B` ; échantillonnage de la loi nulle ;
reproductibilité (seed).
**Prérequis →** 2.6.

### 2.9 Test de permutation `(avancé)`
**Déf.** Loi nulle obtenue en **remélangeant** les données d'une façon qui préserve la
marge mais détruit la structure testée (ici : permuter l'ordre temporel de chaque
numéro).
**Intuition.** « Et si le temps n'avait pas d'importance ? » — on casse l'axe du temps
et on regarde si l'observé reste banal.
**Projet.** Étape 2.5 : p-value des fréquences de n-grammes, malgré le **chevauchement
des fenêtres** (qu'un χ² naïf gérerait mal).
**Approfondir.** Validité exact/asymptotique ; ce que la permutation préserve vs
détruit ; pourquoi elle bat un χ² sur comptes corrélés.
**Prérequis →** 2.8, 1.7.

### 2.10 Bruit blanc & indépendance temporelle `(inter)`
**Déf.** Série de moyenne et variance constantes, à **autocorrélation nulle** pour tout
décalage ≠ 0. L'indépendance des tirages l'implique pour toute série dérivée.
**Intuition.** Aucune mémoire : le passé ne dit rien du futur.
**Projet.** Test 4 (runs, ACF, Ljung-Box) sur la somme et la parité.
**Approfondir.** Fonction d'autocorrélation ; test des runs ; statistique de Ljung-Box
agrégée ; bande `±1,96/√N`.
**Prérequis →** 0.3, 0.4.

---

## 3. Inférence bayésienne

### 3.1 A priori, vraisemblance, posterior `(avancé)`
**Déf.** Théorème de Bayes : `posterior ∝ vraisemblance × a priori`. On part d'une
croyance, les données la mettent à jour.
**Intuition.** Apprendre, c'est réviser une opinion à la lumière des faits.
**Projet.** Étape 2.4 : croyance sur la probabilité de sortie de chaque numéro.
**Approfondir.** Choix de l'a priori (informatif/non) ; influence vs domination des
données ; marginalisation.
**Prérequis →** 2.1, notion de densité.

### 3.2 Conjugaison Beta-Bernoulli `(avancé)`
**Déf.** Voir 1.6 : posterior analytique `Beta(α+k, β+N−k)`, sans simulation.
**Intuition.** La forme de la croyance est stable ; seules ses « tailles » (compteurs)
bougent.
**Projet.** Posteriors par numéro en une addition.
**Approfondir.** Démonstration ; pseudo-observations de l'a priori ; lien avec le
lissage de Laplace.
**Prérequis →** 1.6, 3.1.

### 3.3 Intervalle crédible (vs confiance) `(avancé)`
**Déf.** Intervalle contenant le paramètre avec une probabilité de 95 % **vu les
données** — affirmation directe sur `θ`.
**Intuition.** Enfin ce que le profane croit (à tort) qu'un IC de confiance dit.
**Projet.** Figure 10 : IC crédibles à 95 % par numéro, comparés à 6/49.
**Approfondir.** Quantiles du posterior ; HPD vs equal-tailed ; opposition fine avec
2.7.
**Prérequis →** 3.1, 2.7.

---

## 4. Tests appliqués — Phase 1 (six tests)

### 4.1 T1 — Fréquences (binomiale · χ² · puissance) `(inter)`
**Déf.** Test binomial exact par numéro + bande 95 %, χ² d'uniformité (p Monte-Carlo),
analyse de puissance.
**Projet.** Verdict : aucun numéro « en avance/en retard » ; biais grossiers exclus.
**Approfondir.** Ciblé vs omnibus ; correction sans remise ; biais minimal détectable.
**Prérequis →** 1.1, 2.4, 2.6, 2.8.

### 4.2 T2 — Gaps & mythe du numéro en retard `(inter)`
**Déf.** Distribution des écarts entre sorties vs géométrique ; `P(sort | âge)` plat
autour de 6/49.
**Projet.** Démolit « un numéro en retard est dû ».
**Approfondir.** Sans mémoire ; estimation de `P(sort | âge)` et ses IC.
**Prérequis →** 1.2, 7.1.

### 4.3 T3 — Le numéro « en avance » `(inter)`
**Déf.** `P(sort | série de k apparitions)` testée par binomial exact + Bonferroni.
**Projet.** Démolit « un numéro en avance continue ».
**Approfondir.** Rareté des grands k (n petit → IC larges) ; lecture prudente du bruit.
**Prérequis →** 1.1, 2.5, 7.2.

### 4.4 T4 — Indépendance temporelle `(avancé)`
**Déf.** Runs test, ACF, Ljung-Box sur séries dérivées (somme, parité).
**Projet.** Confirme l'absence de mémoire inter-tirages.
**Approfondir.** Complémentarité runs (signes) vs ACF (corrélation linéaire).
**Prérequis →** 2.10.

### 4.5 T5 — Combinaisons (somme · parité · z-test) `(avancé)`
**Déf.** Somme vs distribution exacte (χ²), parité vs hypergéométrique, z-test de la
moyenne.
**Projet.** Détecte le léger penchant gros numéros (z≈3,2) que le χ² rate.
**Approfondir.** Ciblé ≫ omnibus pour un effet monotone.
**Prérequis →** 1.3, 1.4, 1.5, 2.6.

### 4.6 T6 — Investigation d'anomalie `(inter)`
**Déf.** Le penchant est-il un artefact, un fluke ou un biais réel ? Test de stabilité
sur sous-périodes.
**Projet.** Conclut : faible, stable, mais **inexploitable** (aucun numéro ne dévie).
**Approfondir.** Distinguer détectable (grand N) et exploitable.
**Prérequis →** 4.1, 4.5.

---

## 5. Apprentissage automatique & théorie de la généralisation

### 5.1 Features causales & fuite de données (leakage) `(avancé)`
**Déf.** Une feature au temps `t` ne doit utiliser que l'information `< t`. Sinon on
injecte la réponse dans la question (**leakage**).
**Intuition.** Prédire, c'est décider sans connaître l'avenir ; tricher avec `t`, c'est
mémoriser la réponse.
**Projet.** `gap`, `streak`, `rollfreq`, `cumfreq`, `number_value` (toutes `< t`).
**Approfondir.** Formes subtiles de leakage (normalisation, sélection) ; tests anti-fuite.
**Prérequis →** 0.1.

### 5.2 Normalisation apprise sur le train `(inter)`
**Déf.** Moyenne/écart-type estimés **sur le train seul**, appliqués au test.
**Intuition.** Le jour J, on n'a que les stats du passé pour standardiser.
**Projet.** `StandardScaler.fit(train)` pour logistique/MLP.
**Approfondir.** Leakage par normalisation globale ; pipelines scikit-learn.
**Prérequis →** 5.1, 0.4.

### 5.3 Split temporel vs shuffle `(inter)`
**Déf.** Train ≤ 2020, test après ; **jamais de mélange** (les features cumulatives
feraient fuiter le futur).
**Intuition.** Entraîner sur ce qu'on savait, évaluer sur ce qui est venu après.
**Projet.** Protocole d'évaluation de toute la Phase 2.
**Approfondir.** Validation croisée temporelle (rolling/expanding) ; pourquoi le
shuffle invalide les séries.
**Prérequis →** 5.1.

### 5.4 Log-loss & règle de score propre `(avancé)`
**Déf.** `−[y·ln p + (1−y)·ln(1−p)]`, moyennée. **Règle de score propre** : son
espérance est minimale quand `p` = vraie probabilité.
**Intuition.** Le juge incorruptible : impossible de tricher en bluffant des probas.
**Projet.** Métrique-reine de la Phase 2 ; comparée au plancher.
**Approfondir.** Preuve de propriété propre ; clip numérique `[ε, 1−ε]` ; lien entropie.
**Prérequis →** 0.1, notion de log.

### 5.5 Plancher d'entropie de Bernoulli `(avancé)`
**Déf.** Meilleur log-loss atteignable sous H0 : `H(p) = −p·ln p − (1−p)·ln(1−p) ≈
0,3718 nat` pour `p = 6/49`.
**Intuition.** La barre que **personne** ne peut passer si le tirage est vraiment
aléatoire ; un modèle qui « la bat » triche ou sur-apprend.
**Projet.** Référence absolue de toutes les figures 8–11.
**Approfondir.** Entropie de Shannon ; pourquoi le minimum est atteint à `p` vraie ;
nats vs bits.
**Prérequis →** 5.4.

### 5.6 Score de Brier `(inter)`
**Déf.** `moyenne (p − y)²` : seconde règle de score propre, quadratique, bornée.
**Intuition.** Pénalité douce des probas mal calibrées ; contre-vérification du log-loss.
**Projet.** Colonne de contrôle des tableaux OOS.
**Approfondir.** Décomposition calibration/raffinement ; comparaison avec log-loss.
**Prérequis →** 5.4.

### 5.7 hit@6 `(base)`
**Déf.** Par tirage, nombre des 6 numéros les mieux notés réellement tirés ; référence
hasard `6 × 6/49 ≈ 0,735`.
**Intuition.** Métrique « métier » lisible pour la vidéo.
**Projet.** Illustration (bruitée) dans toutes les figures de modèle.
**Approfondir.** Bruit d'échantillon sur petit test ; pourquoi log-loss reste l'arbitre.
**Prérequis →** 0.2.

### 5.8 Test apparié (Wilcoxon signed-rank) `(avancé)`
**Déf.** Compare deux modèles sur les **mêmes tirages** (pertes appariées),
non-paramétrique.
**Intuition.** En neutralisant la difficulté commune des tirages, on isole la vraie
différence → plus puissant que comparer deux moyennes.
**Projet.** « Cet écart de log-loss est-il réel ou du bruit ? » à chaque modèle.
**Approfondir.** Appariement et réduction de variance ; signed-rank vs t apparié ;
piège « significatif mais pire ».
**Prérequis →** 2.2, 5.4.

### 5.9 Baselines (constante · fréquences · logistique) `(inter)`
**Déf.** Du plus bête (p=6/49) au moins bête (régression logistique sur features).
**Intuition.** Pour juger un modèle, il faut une barre basse honnête.
**Projet.** Étape 2.1 ; la constante incarne le plancher.
**Approfondir.** Pourquoi la constante est imbattable sous H0 ; lecture du coef `gap`≈0.
**Prérequis →** 5.4, 5.10.

### 5.10 Régression logistique `(inter)`
**Déf.** Modèle linéaire de `P(y=1)` via la fonction logistique ; coefficients
interprétables.
**Intuition.** Une frontière linéaire « molle » entre sortir et ne pas sortir.
**Projet.** Baseline 3 ; le coefficient `gap` ≈ 0 réfute le mythe du numéro en retard.
**Approfondir.** Vraisemblance, odds-ratios, régularisation ; lien avec l'entropie
croisée.
**Prérequis →** 5.4, algèbre linéaire de base.

### 5.11 Perceptron multicouche (MLP) `(avancé)`
**Déf.** Réseau de couches denses + non-linéarités ; **approximateur universel**.
**Intuition.** Assez de neurones pour épouser n'importe quelle fonction… y compris le
bruit.
**Projet.** Étape 2.2 (PyTorch, BCEWithLogits) ; témoin négatif (5 features faibles).
**Approfondir.** Rétropropagation, Adam, capacité ; pourquoi il ne mémorise pas ici.
**Prérequis →** 5.10, 5.4.

### 5.12 Importance par permutation `(inter)`
**Déf.** On mélange une feature dans le test et on mesure la **dégradation** de la
log-loss OOS ; ≈ 0 = feature inutile.
**Intuition.** Si casser une feature ne change rien, elle ne portait rien.
**Projet.** Figure 8a : toutes les importances ≈ 0.
**Approfondir.** Model-agnostic ; usage réel OOS vs taille des poids ; corrélations
entre features.
**Prérequis →** 5.4, 2.9.

### 5.13 LSTM & séquences multi-hot `(avancé)`
**Déf.** Réseau récurrent à mémoire ; entrée = fenêtre des `L` derniers tirages en
multi-hot (49-dim/pas) → prédiction du tirage suivant.
**Intuition.** Beaucoup de capacité + mémoire = vraie tentation de mémoriser.
**Projet.** Étape 2.3, la **punchline** : mirage in-sample / effondrement OOS.
**Approfondir.** Cellule LSTM (portes) ; représentation multi-hot ; BCE par numéro.
**Prérequis →** 5.11, 0.1.

### 5.14 Sur-apprentissage, généralisation, le « mirage » `(avancé)`
**Déf.** Un modèle à forte capacité fait baisser la perte **in-sample** (sous le
plancher) sans baisser l'**out-of-sample** (qui stagne/remonte) : il mémorise sans
généraliser.
**Intuition.** Apprendre par cœur ≠ comprendre. L'écart train↔test *est* la preuve.
**Projet.** Cœur narratif de la Phase 2 (figures 9) ; opposition in/out systématique.
**Approfondir.** Biais-variance ; régularisation ; courbes d'apprentissage ; pourquoi
plus de calcul n'achète aucun pouvoir prédictif sous H0.
**Prérequis →** 5.5, 5.13.

---

## 6. Cascade binaire (n-grammes) — étape 2.5

### 6.1 Représentation binaire de l'historique `(base)`
**Déf.** Chaque numéro → séquence de bits (0 absent, 1 tiré) le long des tirages.
**Intuition.** Réduire chaque numéro à son « code-barres » temporel.
**Projet.** Entrée commune du diagnostic n-grammes et du prédicteur.
**Approfondir.** Matrice multi-hot ; contrainte « 6 uns par colonne-tirage ».
**Prérequis →** 0.1.

### 6.2 Diagnostic n-grammes (test sériel) `(avancé)`
**Déf.** Comptage des motifs de `n` bits observés vs attendus (1.7), p-value par
permutation (2.9).
**Intuition.** Si une mémoire existait, certains motifs dévieraient de leur quota.
**Projet.** Figure 11a : motifs collés au théorique, p > 0,05 partout.
**Approfondir.** Fenêtres chevauchantes et corrélation des comptes ; lien NIST.
**Prérequis →** 1.7, 2.9.

### 6.3 Prédicteur « déficit ⇒ dû » & réversion à la moyenne `(avancé)`
**Déf.** Règle du joueur encodée : `p(suivant=1) = clip(2·p0 − taux réalisé)`, causale.
**Intuition.** « En retard ⇒ va sortir » — formellement, miser contre la fréquence
récente.
**Projet.** Figure 11b : log-loss OOS qui **monte** avec `n` → la règle dégrade.
**Approfondir.** Lien avec un modèle de Markov d'ordre `n−1` inversé ; pourquoi
l'anti-persistance n'a pas d'edge.
**Prérequis →** 6.1, 5.4, 7.1.

### 6.4 Convergence n'est pas force de rappel `(avancé)`
**Déf.** La loi des grands nombres fait converger la **proportion** (dénominateur ↑),
pas les **compteurs** : un déficit n'est jamais remboursé.
**Intuition.** La moyenne se dilue, elle ne se corrige pas.
**Projet.** Justification théorique de l'échec de 6.3 ; cœur du mythe du numéro en retard.
**Approfondir.** LGN faible/forte ; martingales ; distinction écart absolu vs relatif.
**Prérequis →** 0.4, 1.1.

---

## 7. Biais cognitifs démontés

### 7.1 Mythe du numéro en retard `(base)`
**Déf.** Croyance qu'un événement « en retard » devient plus probable.
**Projet.** Réfuté par T2 (gaps), le coef `gap`≈0 (2.1), et **formalisé puis mesuré**
en 2.5.
**Approfondir.** Racine psychologique (représentativité) ; lien avec 6.4.
**Prérequis →** 1.2, 6.4.

### 7.2 Le numéro « en avance » `(base)`
**Déf.** Croyance qu'une série de succès se prolonge (« il est lancé »).
**Projet.** Réfutée par T3.
**Approfondir.** Débat empirique (sport) ; pourquoi le lotto tranche net.
**Prérequis →** 1.1.

### 7.3 Illusion de motif & sur-interprétation `(inter)`
**Déf.** Tendance à voir des structures dans le bruit (apophénie) — y compris via des
modèles puissants.
**Intuition.** Le mirage du LSTM est l'illusion de motif, version machine.
**Projet.** Fil rouge narratif reliant Phase 1 et Phase 2.
**Approfondir.** Multiplicité des tests ; survivance des faux positifs ; storytelling
trompeur.
**Prérequis →** 2.5, 5.14.

---

## 8. Données & méthodologie

### 8.1 Acquisition & normalisation des données `(base)`
**Déf.** Extraction depuis la source officielle Loto-Québec, parsing, mise en forme
(`date, n1..n6, bonus`, numéros triés par ligne).
**Projet.** `loader.py` ; 4 377 tirages 1982-2025.
**Approfondir.** Tri par ligne (un tirage = ensemble) ; pièges de parsing de dates.
**Prérequis →** —

### 8.2 Validation structurelle `(base)`
**Déf.** Contrôles : bornes [1,49], 6 numéros distincts, dates uniques, complétude
temporelle.
**Projet.** `validate.py` ; figure 1.
**Approfondir.** Détection de trous ; invariants de jeu.
**Prérequis →** 8.1.

### 8.3 Cross-validation entre sources `(inter)`
**Déf.** Recoupement officiel vs Kaggle (99,8 % de concordance) pour adjuger la source
fiable et démasquer les erreurs (bug 1998-99).
**Projet.** Choix de la source canonique (Phase 0).
**Approfondir.** Cohérence interne vs externe ; arbitrage entre sources.
**Prérequis →** 8.2.

### 8.4 Reproductibilité & configuration retargetable `(inter)`
**Déf.** Pipeline en scripts, seeds fixés, données régénérables ; jeu paramétré par un
seul objet (`GameConfig`, `frozen`).
**Projet.** `config.py` ; rétro-ciblage Québec 49 par un champ.
**Approfondir.** Déterminisme, gel des dépendances (`environment.yml`), `single_draw_
probability` calculée.
**Prérequis →** —

---

## 9. Outils & écosystème (support)

> Niveau pratique ; à expliquer surtout sous l'angle « pourquoi cet outil pour ce
> besoin », pas comme un tutoriel exhaustif.

- **Python** : `@dataclass(frozen=True)`, `@property`, annotations, `pathlib`. `(base)`
- **pandas** : méthodes non in-place (réaffecter), `groupby`, `nunique(axis=1)`,
  `sort_values`+`reset_index`, `.dt`, export parquet/xlsx. `(base)`
- **numpy** : `np.sort(axis=1)`, `bincount`, vectorisation, `default_rng`,
  `argpartition`. `(base)`
- **scipy.stats** : `binom`/`binomtest`, `chi2`, `geom`, `hypergeom`, `norm`, `beta`,
  `wilcoxon`. `(inter)`
- **matplotlib** : gabarit « page de manuel » (Hyp/Dém/Rés/Concl), `rc_context` serif,
  `errorbar`/`stem`/`axhspan`, `savefig(dpi)`. `(inter)`
- **PyTorch** : `nn.Module`, `nn.LSTM`, `BCEWithLogitsLoss`, Adam ; piège Windows
  `KMP_DUPLICATE_LIB_OK=TRUE` avant import (OpenMP), conflit `setuptools` torch(<82)/
  sip(≥75.8.1). `(inter)`
- **scikit-learn** : `StandardScaler`, `LogisticRegression`. `(inter)`
- **git / conda** : commits par étape, `.gitignore`, env dédié `ialexmg_649`. `(base)`

---

*Document de référence vivant. Toute notion nouvelle s'ajoute sous le gabarit de fiche
ci-dessus (Déf./Intuition/Projet/Approfondir/Prérequis), jamais en une ligne.*
