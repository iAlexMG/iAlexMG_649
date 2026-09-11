# iAlexMG — Lotto 6/49 Randomness Analysis

## 🇫🇷 Français

Projet de portfolio en statistiques appliquées. Objectif : **non pas prédire** les
numéros du Lotto 6/49 (impossible pour un tirage indépendant), mais **tester
rigoureusement si l'historique des tirages est distinguable d'un processus
purement aléatoire, uniforme et indépendant** — et quantifier à quel point on ne
peut pas le distinguer.

Le projet démonte deux mythes sur données réelles :
- **Mythe du numéro en retard** : « le 49 est en retard, il est dû ».
- **Le numéro « en avance »** : « le 5 est sorti 4 fois, il est en avance ».

Sous l'hypothèse d'indépendance, la probabilité qu'un numéro sorte au prochain
tirage reste 6/49 ≈ 0.1224, quel que soit le passé. On le prouve empiriquement
(tests statistiques en Phase 1, modèles ML/DL en Phase 2).

## 🇬🇧 English

Applied-statistics portfolio project. Goal: **not to predict** Lotto 6/49 numbers
(impossible for an independent draw), but to **rigorously test whether the draw
history is distinguishable from a purely random, uniform and independent process**
— and quantify how strongly it is not.

It debunks two fallacies on real data: the **overdue-number myth** ("number 49 is
overdue") and the **hot-number myth** ("number 5 is hot"). Under independence,
P(number drawn next | history) stays 6/49 ≈ 0.1224, regardless of the past.

## État du projet / Project status

**FR.** Les phases 0 à 2 sont terminées : validation des données (figure 01), six tests
statistiques (figures 02 à 07), puis la preuve par l'apprentissage automatique, de la régression
logistique au LSTM, et la synthèse (figures 08 à 12). Aucun modèle ne bat le plancher d'entropie
hors échantillon. Les dix documents formatifs de `docs_formatifs/` sont rédigés et publiés sur
[ialexmg.ca](https://ialexmg.ca).

Reste à faire : la phase 3 (scripts vidéo FR et EN) et la version anglaise des rapports et des
documents formatifs.

**EN.** Phases 0 to 2 are complete: data validation (figure 01), six statistical tests
(figures 02-07), then the machine-learning evidence, from logistic regression to LSTM, and the
synthesis (figures 08-12). No model beats the out-of-sample entropy floor. The ten study documents
in `docs_formatifs/` are written and published on [ialexmg.ca](https://ialexmg.ca).

Remaining: phase 3 (FR and EN video scripts) and English versions of the reports and study
documents.

## Data source / Source des données

Dataset: **"Lotto 6/49 Historical Dataset (1982-2025)"** by **markkruger** (Kaggle).
License: **MIT**. 3,622 draws, 1982-06-12 → 2025-11-19.

## Stack

Python 3.12 · pandas · numpy · scipy · matplotlib / seaborn · scikit-learn ·
PyTorch (Phase 2) · pytest. Config retargetable to Québec 49 via `src/config.py`.