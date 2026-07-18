# Quiz & réponses (FR)

> Recueil des mini-quiz du projet **iAlexMG** et de leurs réponses. Sert de
> mémo pédagogique et de support pour la narration vidéo. Organisé par étape/phase.

---

## Étape 0 — Mise en place

**Q. Pourquoi `src/` a-t-il besoin d'un `__init__.py` pour que `import src.config` marche ?**
R. En mode classique, Python ne reconnaît un dossier comme **package importable** que s'il contient un `__init__.py` (même vide). Depuis 3.3 il existe les *namespace packages* sans ce fichier, mais ils créent des cas tordus (surtout avec pytest) → on met des `__init__.py` partout, c'est la convention propre.

**Q. Pourquoi `@dataclass(frozen=True)` pour la config ?**
R. Rend l'objet **immutable** : personne ne peut modifier `n_balls`/`n_drawn` par accident en cours de pipeline.

**Q. Pourquoi `single_draw_probability` en *propriété calculée* plutôt qu'une valeur en dur ?**
R. Elle se **recalcule** depuis `self.n_drawn / self.n_balls` → toujours cohérente avec les champs, et **retargetable** (Québec 49 : on change un seul objet). Coder `6/49` en dur rendrait la config mensongère pour un autre jeu.

**Q. `GameConfig(n_balls=10, n_drawn=2)` → `single_draw_probability` ?**
R. `2/10 = 0,2`.

---

## Phase 0 — Chargement & validation

**Q. Pourquoi « pandas ne modifie pas en place » oblige à réaffecter ?**
R. La plupart des méthodes (`to_datetime`, `sort_values`, `reset_index`, `numpy.sort`) **renvoient une copie**. Sans `df = ...` (ou `df[col] = ...`), le résultat est jeté. Cause n°1 de bugs débutants.

**Q. `df.columns[1:7]` vs `[1:6]` ?**
R. La **borne de fin d'un slice est exclue** : `[1:7]` prend les indices 1→6 (les 6 numéros), `[1:6]` en oublie un.

**Q. Pourquoi `reset_index(drop=True)` *après* `sort_values`, et que fait `drop=True` ?**
R. Trier d'abord, puis renuméroter l'index proprement (sinon le tri remélangerait l'index). `drop=True` **jette** l'ancien index au lieu de le garder comme colonne parasite.

**Q. Comment vérifier que les 6 numéros d'un tirage sont distincts ?**
R. `df[main_cols].nunique(axis=1)` (nb de valeurs uniques par ligne) comparé à `n_drawn` ; `.all()` pour un verdict global.

**Q. Pourquoi `parse_dates=["date"]` est plus sûr que lire en texte puis convertir ?**
R. Le **bon type est garanti dès la lecture** → une étape de moins à oublier, tri chronologique correct, pas de texte résiduel.

**Q. Pourquoi trier les numéros *par ligne* (`np.sort(..., axis=1)`) et pas trier les lignes ?**
R. L'ordre de tirage n'a **aucun sens statistique** (un tirage est un *ensemble* de 6 numéros) ; trier par ligne rend chaque tirage **canonique** et comparable. `axis=1` = le long des colonnes, ligne par ligne.

---

## Phase 1 — Test 1 (Fréquences · binomiale · χ² · puissance)

**Q. H0 et la probabilité qu'un numéro donné sorte à un tirage ?**
R. `p = 6/49 ≈ 0,1224`. Chaque position de tirage contribue `1/49` (pas `1/48`…) car `P(sort en 2e) = (48/49)(1/48) = 1/49` ; donc `6 × 1/49`. Forme combinatoire : `C(48,5)/C(49,6) = 6/49`.

**Q. Conditions de la loi binomiale, respectées ici ?**
R. (1) n essais, (2) 2 issues succès/échec, (3) p constant, (4) essais indépendants. Pour **un** numéro suivi sur N tirages : oui → compte ~ `Binomial(N, 6/49)`. (Le « sans remise » ne joue qu'**au sein** d'un tirage, entre numéros différents.)

**Q. Ce que le χ² teste de différent du binomial par numéro ?**
R. Le χ² est **omnibus** (les 49 comptes d'un coup, 48 ddl) ; le binomial est **ciblé** (un numéro, plus puissant mais il faut savoir où regarder).

**Q. Combien de numéros « hors bande » à 95 % attend-on par pur hasard sur 49 ?**
R. `49 × 0,05 ≈ 2,5`. (D'où l'importance de la correction de Bonferroni.)

**Q. Compte attendu pour le χ² ?**
R. `6N/49 = 536` (6 numéros tirés par tirage) — pas `N/49`.

**Q. Y a-t-il une H1 dans ces tests ?**
R. Oui. H0 = uniforme ; H1 = « pas uniforme » (composite pour le χ²). On ne **prouve** jamais H0 : on la rejette ou on **échoue à la rejeter** + on rapporte la **puissance**.

**Q. La méthode de tirage (boulier vs informatique) change-t-elle l'analyse ?**
R. Non : l'issue est dans tous les cas un sous-ensemble de 6 numéros uniformément choisi parmi `C(49,6)`. On modélise « 6 sans remise, uniformément ». Un biais de méthode serait une violation de H0 → détectable par les tests.

**Q. p naïve (χ²(48)) vs p Monte-Carlo : laquelle est la plus petite, et pourquoi ?**
R. La **Monte-Carlo** (honnête). La vraie loi nulle (sans remise) a une moyenne de `n_balls − n_drawn = 43`, pas 48 ; la naïve, en supposant 48, sous-estime à quel point le χ² observé est normal → elle gonfle la p.

**Q. (Puissance) Qu'est-ce que la puissance d'un test ?**
R. `P(rejeter H0 | H1 vraie)` = `1 − β`. La probabilité de **détecter un vrai effet**.

**Q. (Puissance) Pourquoi est-ce crucial quand on n'a pas rejeté H0 ?**
R. « Absence de preuve ≠ preuve d'absence ». Sans puissance, un non-rejet est ininformatif. La puissance permet de dire : « j'aurais détecté un biais de taille X avec Y % de chances » → on **exclut** les biais assez gros pour qu'on les ait vus.

**Q. (Puissance) Ciblé (binomial) vs global (χ²) : qui détecte un petit biais sur un numéro précis avec moins de données ?**
R. Le **ciblé**. Le χ² dilue le signal sur 48 ddl (il doit « surveiller » les 49 numéros) ; le ciblé concentre toute la puissance sur le numéro visé. (Mais le ciblé suppose qu'on sait *où* regarder.)

**Q. (Quiz d'attente) Avec plus de tirages (N plus grand), le biais minimal détectable est-il plus petit ou plus grand ?**
R. **Plus petit** : l'écart-type relatif de la bande rétrécit en ~`1/√N` → plus de données = on détecte des biais plus fins.

---

## Phase 1 — Test 2 (Gaps vs loi géométrique · mythe du numéro en retard)

**Q. Quel est le modèle aléatoire ? Que mesure-t-on ?**
R. Pour un numéro donné, on mesure le **gap** = nombre de tirages entre deux apparitions successives. Sous H0, à chaque tirage le numéro est « présent » (succès, p = 6/49) ou « absent » (échec), **indépendamment** — un processus de Bernoulli. Le gap est le **temps d'attente** entre deux succès.

**Q. Pourquoi la loi géométrique ? Paramètre et espérance ? Lien avec la binomiale ?**
R. Le temps d'attente (nb d'essais jusqu'au prochain succès) d'un processus de Bernoulli suit une loi **géométrique** de paramètre `p = 6/49`, d'espérance `1/p = 49/6 ≈ 8,17`. C'est **la même pièce** que la binomiale : la binomiale compte les succès sur N essais fixés ; la géométrique compte les essais jusqu'à un succès. Deux facettes du même processus.

**Q. La propriété « sans mémoire » et en quoi elle réfute « il est dû » ?**
R. `P(T > m+n | T > m) = P(T > n)` : le processus ne « se souvient » pas du temps déjà attendu. Qu'un numéro soit absent depuis 5 ou 30 tirages, sa probabilité de sortir au prochain reste **6/49**. Le passé ne porte **aucune** information prédictive → le mythe du numéro en retard est faux.

**Q. (Quiz d'attente) Autour de quelle valeur P(sort | âge) doit-elle osciller, et l'IC doit-il la contenir ?**
R. Autour de **6/49 ≈ 0,122** ; oui, les IC à 95 % doivent (presque toujours) la contenir, quel que soit l'âge.

---

## Phase 1 — Test 3 (Le numéro « en avance »)

**Q. Le modèle / H0 : qu'est-ce qu'une « série » et que vaut P(sort | série de k) sous H0 ?**
R. La **série (streak)** d'un numéro = nombre de tirages **consécutifs** où il vient d'apparaître, juste avant t. Sous H0 (indépendance), `P(sort en t | série de k) = 6/49`, **quel que soit k** : les tirages étant indépendants, la série récente ne porte aucune information. Le mythe du numéro en avance prédit `> 6/49` ; H0 dit `= 6/49`.

**Q. Quelle loi / quel test pour chaque longueur de série k ?**
R. Pour chaque k, on a `n_k` occasions (un numéro était sur une série de k) et on compte combien de fois il **réapparaît** au tirage suivant → `Binomial(n_k, 6/49)`. Test **binomial exact** par k, avec IC.

**Q. Pourquoi corriger (Bonferroni) ? Et le problème des grands k ?**
R. On teste plusieurs k → comparaisons multiples → correction `α/(nb de k)`. Pour les **grands** k, `n_k` est **petit** (apparaître k fois d'affilée a une proba ≈ (6/49)^k, minuscule) → IC larges → un `P(sort)` élevé à k=4 est probablement du **bruit**, pas un signal.

**Q. (Quiz d'attente) Si P(sort | série de 4) ≈ 0,19 mais n ≈ 37, est-ce une preuve de mythe du numéro en avance ?**
R. **Non.** On regarde : le `n` (minuscule), l'**IC** (large, et il contient 6/49), la **p-value** (non significative) et **Bonferroni**. Tout pointe vers du bruit d'échantillon, pas un signal.

---

## Phase 1 — Test 4 (Indépendance · runs · ACF · Ljung-Box)

**Q. H0 en termes temporels : à quoi doit ressembler une série dérivée (somme par tirage) ?**
R. À du **bruit blanc** : aucune structure dans le temps, aucune mémoire d'un tirage à l'autre.

**Q. Runs test vs ACF/Ljung-Box : que détecte chacun, pourquoi deux outils ?**
R. Le **test des runs** détecte une non-aléatoire dans la **séquence des signes** (au-dessus/en dessous de la médiane) : trop peu de runs = regroupement, trop = alternance. L'**ACF/Ljung-Box** détecte l'**autocorrélation linéaire** (un tirage corrèle-t-il avec t−1, t−2…), Ljung-Box agrégeant plusieurs décalages en un seul test. Deux angles complémentaires sur « y a-t-il de la mémoire ? ».

**Q. Définition du bruit blanc ? Pourquoi l'indépendance des tirages l'implique-t-elle ?**
R. Bruit blanc = moyenne constante, variance constante, **autocorrélation nulle** à tout décalage ≠ 0. Si les tirages sont indépendants, la somme d'un tirage est calculée à partir de tirages indépendants → les sommes successives sont indépendantes → aucune autocorrélation → bruit blanc.

**Q. (Quiz d'attente) Sur 40 décalages ACF, combien hors bande attend-on sous indépendance parfaite ?**
R. ≈ `40 × 0,05 = 2`. Quelques dépassements isolés sont donc **attendus**, pas alarmants.

---

## Phase 1 — Test 5 (Combinaisons · somme · parité · z-test)

**Q. Parité : pourquoi hypergéométrique et non binomiale ?**
R. Sur 1 à 49 il y a **24 pairs** (2…48) et **25 impairs** (1…49). On tire 6 **sans remise** : tirer un pair réduit le stock de pairs restants → la probabilité change à chaque pioche. La loi exacte du nombre de pairs est donc **hypergéométrique** (la binomiale supposerait un tirage *avec* remise, p constant).

**Q. Somme : pourquoi la distribution exacte plutôt que l'approximation normale ?**
R. On peut **énumérer** les `C(49,6)` combinaisons et compter combien donnent chaque somme → pmf **exacte**, sans approximation, valable jusque dans les **queues** (là où le théorème central limite est le moins fiable).

**Q. z-test sur la moyenne : pourquoi plus puissant qu'un χ² pour un penchant bas/haut ?**
R. Un penchant **monotone** décale la **moyenne** : tout le signal se concentre dans **un seul** nombre. Le χ² sur la forme entière éparpille son attention sur de nombreuses cellules → il **dilue** un décalage directionnel. Ciblé (moyenne/z) ≫ omnibus (χ²), comme en T1.

**Q. (Quiz d'attente) La forme passe le χ² (p > 0,05) mais le z est grand : est-ce contradictoire ?**
R. **Non, complémentaire.** Le χ² (omnibus, ~159 cellules) dilue un petit décalage monotone et le rate ; le z (ciblé) le capte. C'est la démonstration concrète « ciblé ≫ omnibus » — exactement la leçon de T1.

---

## Phase 1 — Test 6 (Investigation de l'anomalie)

**Q. L'artefact de transcription est-il plausible ?**
R. Non. Les données viennent de la **source officielle** Loto-Québec, et la cross-validation (Phase 0) a montré 99,8 % de concordance avec Kaggle + 0 doublon interne. Les valeurs sont donc fiables : le penchant est dans les résultats publiés, pas une erreur de saisie.

**Q. Comment distinguer un fluke d'un biais réel et persistant ?**
R. On découpe l'historique en **sous-périodes indépendantes** (décennies, tranches de 5 ans) et on regarde si le penchant (moyenne > 25) est **stable** partout. Un biais réel serait consistant ; un fluke serait concentré sur une période isolée.

**Q. Même réel, pourquoi le biais est-il inexploitable ?**
R. Parce que T1 + Bonferroni ont montré qu'**aucun numéro individuel ne dévie** significativement. Un décalage de +0,27 sur le numéro moyen (~1 %) ne dit pas *quels* numéros jouer ; gagner exige de matcher 6 numéros exacts, pas d'avoir la bonne moyenne. Statistiquement détectable (grand N), pratiquement nul.

---

## Phase 2 — Sous-étape 2.1 (Features causales · baselines · harnais d'éval)

**Q1. Pourquoi chaque feature au temps *t* doit-elle être calculée *strictement* sur l'information avant *t* (< t, pas ≤ t) ?**
R. Un modèle ne « prédit » que s'il ne voit que le passé au moment de décider. Inclure le tirage *t* dans ses propres features = injecter la réponse dans la question = **leakage**. Ex. : `gap` recalculé en incluant *t* vaudrait 0 pile pour les numéros qui viennent de sortir → le modèle « apprend » gap=0 ⇒ sorti, performance fabuleuse mais **irréalisable** (au moment de parier on ne connaît pas encore *t*). Règle de fer : feature(t) n'utilise que les tirages 0…t−1.

**Q2. Pourquoi un split temporel (train ≤ 2020, test après) et pas un shuffle ?**
R. Le shuffle placerait des tirages futurs au train et passés au test. Surtout, nos features sont **cumulatives** (`cumfreq`, `rollfreq`, `gap` dépendent de tout l'historique antérieur) : une ligne de test « du passé » aurait des features calculées à partir de tirages qui, mélangés, sont au train → le test n'est plus hors-échantillon (leakage). Le split temporel est le seul qui imite la réalité : entraîner sur ce qu'on savait, évaluer sur ce qui est venu après.

**Q3. D'où vient le plancher de log-loss ≈ 0,372, et pourquoi est-ce un plancher ?**
R. Chaque numéro est un Bernoulli de paramètre p = 6/49 ≈ 0,1224. Le meilleur log-loss atteignable est l'entropie binaire `H(p) = −p·ln p − (1−p)·ln(1−p) ≈ 0,257 + 0,115 = 0,372 nats`. C'est un plancher car la log-loss est une **règle de score propre** : son espérance est minimisée exactement quand la proba prédite = la vraie proba. Sous aléa uniforme/indépendant, personne ne peut faire mieux durablement hors-échantillon ; « battre » 0,372 sur le test = sur-apprentissage du bruit (ou leakage), qui s'effondre au test suivant.

**Q4. Pourquoi normaliser les features avec les stats du train seul ?**
R. Moyenne/écart-type sont des paramètres **appris**. Les calculer sur l'ensemble complet laisse le test influencer la transformation → leakage (subtil mais réel). On *fit* le scaler sur le train, on *applique* au test avec ces constantes — ce qui reflète aussi la réalité (le jour J on n'a que les stats du passé).

**Q-B1. Quelle relation `gap → P(sortie)` un modèle honnête doit-il trouver, et qu'attend-on du coefficient logistique sur `gap` ?**
R. Sous aléa, le tirage est sans mémoire : P(sortie au prochain) = 6/49 quel que soit le gap → relation **plate**. Le mythe du numéro en retard prédirait une pente positive (« dû »), le mythe du numéro en avance une pente négative (« en avance ») ; la vérité = pente nulle (les gaps suivent une géométrique, cf. T2). Donc le **coefficient sur `gap` doit être indistinguable de 0** (IC couvrant 0). Un coef significatif hors-échantillon = chercher le leakage avant de crier découverte.

**Q-B2. Quelle proportion moyenne de `y = 1` attend-on sur le panel ?**
R. 6 cellules à 1 sur 49 par tirage → **6/49 ≈ 0,1224**. C'est le **taux de base** : la baseline constante prédisant 0,1224 partout doit retomber pile dessus, et c'est ce taux qui fixe le plancher d'entropie 0,372.

---

## Phase 2 — Sous-étape 2.2 (MLP · importance par permutation)

**Q-D1. Pourquoi un MLP peut *mémoriser* le train sans *généraliser* ?**
R. Un MLP est un **approximateur universel** : avec assez de neurones il épouse n'importe quelle fonction, y compris les **coïncidences** du train. Sans signal réel, il « apprend » ces accidents → log-loss in-sample qui peut descendre sous 0,372, mais qui **remonte** au plancher hors-échantillon. Cet écart in-sample↘ / OOS↗ est la **signature du sur-apprentissage sur du bruit** (amplifiée au LSTM en 2.3).

**Q-D2. C'est quoi l'importance par permutation ?**
R. On **mélange aléatoirement une colonne de feature** dans le test (on casse son lien avec la cible) et on mesure de combien la log-loss OOS se **dégrade**. Forte dégradation = signal réel ; ≈ 0 = feature inutile. Avantages : **model-agnostic**, et mesure l'usage **réel hors-échantillon** (pas la taille des poids, trompeuse).

**Q-D3. Pourquoi s'attend-on à du plat (importances ≈ 0) ?**
R. Phase 1 + baseline 2.1 ont montré qu'il n'y a **aucun signal causal** : permuter une feature inutile ne change rien. Le coef `gap`≈0 de 2.1 le préfigurait. Une importance grosse **et stable OOS** ferait chercher un leakage avant de crier victoire.

**Q-D4. Pourquoi rapporter la log-loss in-sample ET out-of-sample ?**
R. Pour **rendre le mirage visible** : seule la comparaison des deux révèle le sur-apprentissage. Un chiffre OOS seul ne dit pas si le modèle a « cru » apprendre. C'est le dispositif narratif central de la Phase 2.

**Résultat observé (2.2)** : in-sample 0,3719 ≈ OOS 0,3721 ≈ plancher 0,3718 (le MLP n'a que 5 features faibles, pas de quoi mémoriser → témoin négatif) ; importances toutes ≈ 0 (max `gap` +0,001) ; hit@6 0,69 < hasard 0,735. **Piège du test apparié** : MLP vs constante p=0,029 « significatif »… mais le MLP est *plus mauvais* (0,3721 > 0,3718) → « significatif » ne veut pas dire « a trouvé un signal » ; ici la complexité **nuit**.

---

## Phase 2 — Sous-étape 2.3 (LSTM · mémorisation vs généralisation)

**Q-E1. Pourquoi le LSTM fait *enfin* apparaître le mirage, alors que le MLP ne l'a pas montré ?**
R. On change la **représentation d'entrée**. Le MLP voyait 5 features faibles par cellule — trop peu pour mémoriser. Le LSTM avale la **séquence multi-hot** des L derniers tirages (49-dim par pas) + une mémoire récurrente → des **milliers de paramètres**, assez de capacité pour mémoriser les coïncidences du train. C'est le terreau du sur-apprentissage : in-sample qui plonge sous 0,372, OOS qui remonte.

**Q-E2. Quelle est la cible, et pourquoi reste-t-elle un problème à 6/49 ?**
R. À partir de la fenêtre des L derniers tirages, on prédit le **multi-hot du tirage suivant** : 49 probabilités (sigmoïde, BCE par numéro). La vérité-terrain reste 6 succès sur 49 → le **plancher 0,372 par numéro** s'applique tel quel. Le réseau a beau être sophistiqué, la cible est irréductiblement aléatoire.

**Q-E3. À quoi ressemble « l'effondrement » qu'on filme ?**
R. À deux courbes de log-loss par epoch : **train** qui descend **sous** le plancher (mémorisation), **OOS** qui **stagne/remonte** au-dessus (effondrement). L'écart qui se creuse = sur-apprentissage pur. Le hit@6 OOS reste sous 0,735.

**Q-E4. Pourquoi est-ce une preuve plus convaincante que la Phase 1 pour un profane ?**
R. La Phase 1 parle en p-values, austère. Ici on **voit** un réseau de neurones de pointe — censé « tout prédire » — échouer à battre une simple ligne droite (le plancher) malgré toute sa puissance. Viscéral : *si même un LSTM n'y arrive pas, c'est qu'il n'y a rien à prédire.*

**Résultat observé (2.3)** : train 0,3721 → **0,3659** (sous le plancher = mémorisation) ; test 0,3727 → **0,3754** (au-dessus, monte) ; écart qui se creuse epoch après epoch. Test apparié LSTM vs constante : **p<0,0001, LSTM PIRE**. hit@6 OOS oscille (0,67–0,77) autour du hasard sans avantage stable = bruit. Le modèle le plus puissant échoue le plus franchement.

---

## Phase 2 — Sous-étape 2.4 (Bayésien Beta-Bernoulli)

**Q-F1. Pourquoi Beta-Bernoulli ? C'est quoi la conjugaison ?**
R. Chaque numéro suit un Bernoulli de paramètre θ. On met un a priori **Beta(α,β)** sur θ. La Beta est le **conjugué** du Bernoulli/binomial : après k sorties sur N tirages, le posterior est **encore une Beta**, analytique : `Beta(α+k, β+N−k)`. Pas de MCMC — juste une addition. Exact et élégant.

**Q-F2. Quel a priori, et pourquoi est-ce honnête ?**
R. **Uniforme Beta(1,1)** (ignorance totale) : on ne **suppose pas** la réponse, on laisse les 4 377 tirages parler. Avec autant de données, l'a priori (1 pseudo-observation) est **noyé** par la vraisemblance.

**Q-F3. IC crédible vs IC de confiance ?**
R. L'IC **crédible** dit ce que le profane croit qu'un IC dit : « 95 % de probabilité que θ soit dans l'intervalle, **vu les données** ». L'IC **de confiance** parle de la procédure (« 95 % des intervalles ainsi construits contiendraient θ »), pas de ce θ-ci. Le bayésien fait une **affirmation directe sur le paramètre**.

**Q-F4. Qu'est-ce qui validerait H0 ici ?**
R. Si les 49 IC crédibles à 95 % **contiennent 6/49**, aucun numéro n'est crédiblement « en avance » ou « en retard ». Sur 49, ~2-3 IC ratant 6/49 par hasard restent attendus. On **quantifie l'ordinaire** au lieu de seulement « ne pas rejeter ».

**Résultat observé (2.4)** : moyennes posterieures resserrées (0,1112–0,1350) autour de 6/49 ; **4 IC ratent 6/49** (attendu ~2), dont 3 au-dessus (n° 31,34,45) — encore le penchant gros numéros. Indépendance : corrélation moyenne hors-diag **−0,02083 = exactement −1/48** (mécanique pure), aucune dépendance au-delà. Le bayésien confirme l'aléa par un chemin indépendant du fréquentiste.

---

## Phase 2 — Sous-étape 2.5 (Cascade binaire / n-grammes)

**Q-G1. La cascade n-grammes, c'est quoi au juste — un réseau de neurones ?**
R. Non : c'est une **analyse de n-grammes** (fréquence des blocs de n bits de la séquence binaire de chaque numéro), pas un réseau entraîné. C'est la famille des tests **block frequency / sériel** (suite NIST de validation d'aléa). 1 bit = fréquence pure = Test 1 ; le test prend son sens dès 2 bits (structure temporelle).

**Q-G2. Pourquoi la règle « un motif en déficit est dû » est-elle fausse ?**
R. C'est le **mythe du numéro en retard** habillé. Sous indépendance, `P(bit suivant=1)=6/49` quel que soit le contexte. La convergence des proportions vient de ce que le **dénominateur grossit** (loi des grands nombres), pas d'un rattrapage des compteurs : un déficit n'est **jamais remboursé**.

**Q-G3. Pourquoi une p-value par permutation plutôt qu'un χ² pour le diagnostic ?**
R. Les fenêtres n-grammes **se chevauchent** → leurs compteurs sont corrélés ; un χ² naïf (compteurs supposés indépendants) **sur-déclare** des écarts. Le **remélange du temps** de chaque numéro construit une loi nulle valide (préserve la fréquence marginale, détruit la structure temporelle).

**Q-G4. Comment encode-t-on la règle « déficit ⇒ dû » pour la tester ?**
R. En **réversion à la moyenne** : `p(suivant=1) = clip(2·p0 − taux réalisé)`, où le taux réalisé = fréquence empirique de complétion du contexte (n−1 bits), comptée **causalement** (historique < t). Déficit → on prédit plus, surplus → moins. Passée dans le harnais OOS, elle ne doit pas battre le plancher.

**Résultat observé (2.5)** : diagnostic — permutation p = 0,83/0,80/0,72/0,36 (n=2→5), aucune structure de bloc, motifs collés au théorique. Prédicteur — log-loss OOS = **plancher à n=1 (0,3718) puis MONTE monotone jusqu'à 0,3762** (n=5) : plus on applique la règle du déficit, plus on se trompe. Test apparié : cascade pire que le plancher. **Le mythe du numéro en retard, mesuré et réfuté.**
