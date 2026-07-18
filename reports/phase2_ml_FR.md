# Phase 2 — ML / Deep Learning comme preuve empirique (FR)

> Rapport de narration vivant. La Phase 1 a montré, par des **tests statistiques
> classiques**, qu'on échoue à distinguer l'historique d'un tirage uniforme et
> indépendant. La Phase 2 le démontre autrement : on lâche des modèles d'apprentissage
> de plus en plus puissants sur les données et on vérifie qu'ils **n'arrivent pas** à
> battre le hasard **hors-échantillon**. L'effondrement in-sample → out-of-sample
> *est* la démonstration.

## Le dispositif (commun à toute la phase)

- **Représentation** : on transforme l'historique en **panel** de cellules `(tirage t,
  numéro j)`, j = 1…49. Cible binaire `y[t,j] = 1` si j est tiré au tirage t. Tout
  modèle prédit `p[t,j] = P(j sort au tirage t | passé)`. Panel = (4 377 − 1) × 49 =
  **214 424 lignes** (le premier tirage est exclu, faute d'historique).
- **Features causales** (strictement < t, zéro fuite du futur) : `gap` (tirages depuis
  la dernière sortie), `streak` (présences consécutives), `rollfreq` (fréquence sur
  les 50 derniers tirages), `cumfreq` (fréquence cumulée), `number_value` (j/49).
- **Protocole anti-triche** : split **temporel** (train ≤ 2020 : 188 846 lignes ;
  test > 2020 : 25 578 lignes), **jamais de shuffle** (features cumulatives → un
  mélange ferait fuiter le futur dans le passé), normalisation apprise **sur le train
  seul**, seeds fixés, **test apparié** (Wilcoxon par tirage) pour juger si un écart
  est réel ou du bruit.
- **Métriques & plancher** : log-loss (base e) et Brier sont des **règles de score
  propres** — leur espérance est minimisée quand la proba prédite égale la vraie proba.
  Le **plancher** est donc l'entropie binaire de p = 6/49 :
  `H(6/49) = −p·ln p − (1−p)·ln(1−p) ≈ **0,3718 nat**`. Aucun modèle honnête ne peut y
  passer durablement sous H0. `hit@6` (numéros les mieux classés réellement tirés) a
  pour référence hasard `6 × 6/49 ≈ 0,735`.

---

## 2.1 — Baselines + harnais d'évaluation

Trois baselines, du plus bête au moins bête : **constante** (p = 6/49 partout),
**fréquences** (p[j] = fréquence du numéro apprise sur le train), **régression
logistique** (sur les 5 features normalisées).

| Modèle | log-loss OOS | Brier | hit@6 |
|---|---|---|---|
| constante 6/49 | 0,3718 | 0,1075 | 0,680 |
| fréquences | 0,3720 | 0,1075 | 0,684 |
| logistique | 0,3719 | 0,1075 | 0,730 |
| **plancher** | **0,3718** | — | **0,735** |

**Lecture.** Les trois baselines sont **collées au plancher**. La constante l'atteint
*pile* (elle prédit le vrai taux de base). La logistique est même très légèrement
*pire* que la constante. Le **coefficient logistique sur `gap` ≈ 0** (+0,0017) : pas de
mythe du numéro en retard, pas de mythe du numéro en avance — le modèle, libre d'exploiter le retard d'un
numéro, choisit de l'ignorer. Le plus gros coefficient, `number_value` (+0,025), est le
fantôme du léger penchant vers les gros numéros détecté en Phase 1 (T5, z≈3,2) ; il ne
sert à rien (hit@6 < hasard). **Test apparié logistique vs constante : p = 0,14 →
aucun écart significatif.**

---

## 2.2 — MLP + importance par permutation

On monte d'un cran : un **MLP** (PyTorch, deux couches de 64 neurones, BCEWithLogits),
bien plus capable que la logistique. S'il existait un signal, ce réseau non-linéaire
devrait le capter.

**Le mirage… n'a pas eu lieu — et c'est le bon résultat.** Log-loss in-sample 0,3719,
out-of-sample 0,3721, plancher 0,3718 : **tout est collé au plancher** (Figure 8b). Avec
seulement 5 features faibles, le MLP n'a rien à mémoriser ; il sert ici de **témoin
négatif**. Le vrai mirage spectaculaire (in-sample qui plonge, OOS qui s'effondre)
viendra au LSTM (2.3), nourri de la séquence multi-hot complète.

**Importance par permutation** (Figure 8a) : en mélangeant chaque feature dans le test,
la dégradation maximale de log-loss est **+0,001 nat** (`gap`) — du bruit. Aucune
feature ne porte de signal exploitable.

**Le piège du « significatif ».** Le test apparié MLP vs constante donne **p = 0,029**,
formellement « significatif »… mais dans le **mauvais sens** : le MLP (0,3721) est
*significativement pire* que la bête constante (0,3718). Leçon clé pour la narration :
« significatif » ≠ « a trouvé un signal ». Ici, le seul effet détectable est que **la
complexité dégrade la prédiction**. L'effet est minuscule (~0,0003 nat) et négatif —
détectable sur des centaines de tirages mais pratiquement nul, et nuisible.

*Artefacts : `figures/fig08_phase2_mlp.png` ; code `src/models/mlp.py`,
`src/models/plotting.py`.*

---

## 2.3 — LSTM : mémorisation vs généralisation (la punchline)

Sommet de l'échelle de modèles. On change la **représentation** : le LSTM (PyTorch,
`nn.LSTM`, 64 unités) avale la **séquence multi-hot** des `L = 10` derniers tirages
(49 dimensions par pas) et prédit le multi-hot du tirage suivant (49 sigmoïdes, BCE par
numéro). Soudain le modèle a des milliers de paramètres et une mémoire récurrente :
assez de capacité pour mémoriser.

**Le mirage, enfin visible.** On journalise la log-loss train ET out-of-sample à chaque
epoch (Figure 9a) :

| epoch | train | test |
|---|---|---|
| 1 | 0,3721 | 0,3727 |
| 11 | 0,3714 | 0,3722 |
| 31 | 0,3689 | 0,3732 |
| 50 | **0,3659** | **0,3754** |

La courbe d'entraînement **plonge sous le plancher** (0,3659 ≪ 0,3718) — le réseau
mémorise les coïncidences du passé. La courbe hors-échantillon **remonte au-dessus**
(0,3754) et continue de grimper : **effondrement**. L'écart train↔test se creuse epoch
après epoch — la signature visuelle du sur-apprentissage sur du bruit. Le **test apparié
confirme : LSTM significativement pire que la constante 6/49 (p < 0,0001)**.

**Honnêteté sur hit@6.** La métrique hit@6 OOS finit à 0,747, *au-dessus* du hasard
0,735 — mais elle **oscille sauvagement** (0,67 à 0,77, Figure 9b) sur seulement 522
tirages test : c'est du **bruit d'échantillon**, pas un avantage. La log-loss et le test
apparié, robustes, tranchent sans ambiguïté : le LSTM est pire en dehors.

**Punchline.** Le modèle le plus sophistiqué échoue le plus franchement. Plus on le
laisse apprendre, plus il s'illusionne sur le passé sans jamais gagner un pouce sur
l'avenir. *Si même un LSTM n'extrait rien, c'est qu'il n'y a rien à extraire.*

*Artefacts : `figures/fig09_phase2_lstm.png` ; code `src/features/sequences.py`,
`src/models/lstm.py`, `src/models/plotting.py`.*

---

## 2.4 — Estimation bayésienne (Beta-Bernoulli)

Changement d'angle : on quitte le fréquentiste (tester, rejeter/non-rejeter) pour le
**bayésien** (estimer une croyance). Chaque numéro a une probabilité de sortie θ
incertaine ; a priori **uniforme Beta(1,1)** — on ne présuppose rien. La Beta étant
**conjuguée** du Bernoulli, le posterior est analytique : après N tirages dont k sorties,
`θ ~ Beta(1+k, 1+N−k)`. Aucune simulation, juste une addition.

**Intervalle crédible (≠ confiance).** L'IC crédible à 95 % autorise l'affirmation
directe que le profane croit (à tort) faire un IC fréquentiste : « il y a 95 % de
probabilité que θ soit dans cette bande, **vu les données** ».

**Résultats** (Figure 10) : les 49 moyennes posterieures se serrent autour de 6/49
(0,1112 à 0,1350). **4 intervalles crédibles sur 49 ratent 6/49** (attendu ~2 par pur
hasard) — dont 3 *au-dessus* de la ligne (n° 31, 34, 45), un seul en dessous (n° 14) :
ce déséquilibre vers le haut est, une fois de plus, le faible penchant monotone vers les
gros numéros vu en Phase 1 (T5/T6). Trop ténu et non ciblé pour être exploitable.

**Contrôle d'indépendance** : la corrélation moyenne hors-diagonale des sorties vaut
**−0,02083**, soit *exactement* l'attendu mécanique −1/48 (contrainte « 6 sorties par
tirage ») ; `max|corr| = 0,062`. Aucune dépendance au-delà du mécanique : les numéros
sont indépendants.

**Conclusion.** Là où le fréquentiste « échoue à rejeter », le bayésien **quantifie
positivement l'ordinaire** : chaque numéro est crédiblement banal. Deux paradigmes
indépendants, une même conclusion.

*Artefacts : `figures/fig10_phase2_bayesien.png` ; code `src/models/bayesian.py`,
`src/models/plotting.py`.*

---

## 2.5 — Cascade binaire (n-grammes) : le mythe du numéro en retard formalisé

Modèle proposé par Alex, construit honnêtement en **deux volets**. On représente
l'historique de chaque numéro en bits (0 absent, 1 tiré) et on analyse les motifs de
longueur croissante (1, 2, 3… n bits). Pour chaque motif, on compare sa probabilité
**théorique** (sous i.i.d., `p^a·(1−p)^b`) à sa probabilité **réalisée**.

**Volet A — diagnostic (test sériel).** Les fréquences de blocs observées vs attendues,
avec p-value par **permutation** (le remélange du temps gère le chevauchement des
fenêtres, là où un χ² naïf sur-déclarerait) :

| n bits | 2 | 3 | 4 | 5 |
|---|---|---|---|---|
| permutation p | 0,83 | 0,80 | 0,72 | 0,36 |

Tous ≫ 0,05 : **aucune structure de bloc**. Les motifs collent au théorique (Figure 11a).
Belle généralisation de T1 (1 bit = fréquence) jusqu'au test sériel multi-bits.

**Volet B — le piège, exécuté.** On encode la règle « un motif en déficit est dû » en
**réversion à la moyenne**, `p(suivant=1) = 2·(6/49) − taux réalisé`, calculée
causalement (historique < t), et on la passe dans le harnais OOS :

| n bits | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| log-loss OOS | **0,3718** | 0,3719 | 0,3723 | 0,3730 | **0,3762** |

À n=1 la règle dégénère en fréquence (≈ 6/49) et touche le plancher ; puis la log-loss
**monte de façon monotone** (Figure 11b) : **plus on applique la logique du déficit, plus
on se trompe**. Le test apparié classe la cascade « pire » que le plancher.

**Le point dur.** La convergence n'est pas une force de rappel : la loi des grands nombres
**dilue la proportion** (le dénominateur grossit), elle ne **rembourse pas les compteurs**.
Un déficit n'est jamais « dû ». C'est le mythe du numéro en retard, formalisé puis **réfuté sur
les données** — un test d'aléa rigoureux et la démolition d'une stratégie de pari, dans un
seul modèle.

*Artefacts : `figures/fig11_phase2_cascade.png` ; code `src/models/cascade.py`,
`src/models/plotting.py`.*

---

## 2.6 — Synthèse : rien ne prédit le tirage

![Synthèse de la Phase 2](../figures/fig12_phase2_synthese.png)

On réunit toute la Phase 2 sur un seul graphique. Tous les modèles sont évalués sur la
**même période hors-échantillon** (tirages > 2020), avec la même log-loss propre, et
rangés du plus simple au plus complexe. Plancher d'entropie de Bernoulli ≈ **0,3718** nat.

**L'échelle de modèles, hors-échantillon (Figure 12a).** L'échelle est plate :

| Modèle | Log-loss OOS | Écart au plancher |
|---|---|---|
| Constante 6/49 | 0,3718 | −0,0000 |
| Fréquences | 0,3720 | +0,0002 |
| Logistique | 0,3719 | +0,0001 |
| MLP | 0,3721 | +0,0003 |
| LSTM | 0,3754 | +0,0036 |
| Cascade (n = 3) | 0,3723 | +0,0005 |
| *plancher* | *0,3718* | — |

De la constante au LSTM, **toutes les log-loss OOS se serrent sur le plancher** ; aucune
ne passe en dessous. La seule à s'en écarter nettement — le LSTM (+0,0036) — le fait dans
le **mauvais sens** : plus de capacité, mais une prédiction *pire*.

**Le mirage in-sample (Figure 12b).** Les deux réseaux profonds peuvent être amenés à
*sembler* compétents sur le train :

| Réseau | Log-loss in-sample | Log-loss out-of-sample |
|---|---|---|
| MLP | 0,3719 | 0,3721 |
| LSTM | 0,3659 | 0,3754 |

In-sample, le LSTM descend jusqu'à **0,3659** (sous le plancher) : il **mémorise**. Mais
cette compétence **s'évapore** hors-échantillon (0,3754, au-dessus du plancher), et l'écart
ne cesse de se creuser au fil des epochs. C'est du **bruit mémorisé**, pas de la
généralisation.

> **Conclusion de la Phase 2.** Aucun modèle — constante, fréquences, logistique, réseau
> de neurones maison ou LSTM — ne bat un simple pari 6/49 hors-échantillon. La seule
> structure apprenable est le minuscule penchant statique vers les gros numéros (Phase 1),
> jamais un timing, jamais une mémoire utile ; et la « compétence » in-sample des modèles
> profonds est un mirage de sur-apprentissage. **Empiriquement, à travers six modèles et
> deux paradigmes, le tirage du Lotto 6/49 est imprévisible.**

*Artefacts : `figures/fig12_phase2_synthese.png` ; code `src/models/run_phase2_synthesis.py`,
`src/models/plotting.py` (`make_synthesis_figure`).*
