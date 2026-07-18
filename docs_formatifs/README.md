# Documents formatifs avancés — projet iAlexMG

Série de documents formatifs **de niveau avancé** expliquant en profondeur chaque
concept du projet **iAlexMG** (analyse statistique de l'aléa du Lotto 6/49 :
49 numéros, 6 tirés, 4 377 tirages officiels Loto-Québec 1982-2025).

- **Source de vérité** : [`../reports/concepts_FR.md`](../reports/concepts_FR.md)
  (référence détaillée, fiches *Déf. / Intuition / Projet / Approfondir / Prérequis*).
- **Gabarit de chaque fiche-concept** : Titre + niveau + prérequis →
  *En une phrase* → *Intuition* → *Formalisation* (dérivations) → *Dans iAlexMG* →
  *Pièges & malentendus* → *Pour vérifier ta compréhension* → *Pour aller plus loin*,
  puis *Réponses aux exercices* en fin de fichier. (La table des matières n'est **pas**
  écrite à la main : elle est générée à l'export, voir plus bas.)
- **Convention H₀/H₁** : pour tout concept impliquant un **test**, H₀ **et** H₁ sont
  énoncés ensemble (couplet en gras au cadrage du test).
- **Format** : Markdown (rend nativement le LaTeX) ; export `.docx` via
  [`_export_docx.ps1`](_export_docx.ps1). LaTeX standard (éviter `\dbinom` → `\binom`).
- **Organisation** : **un fichier par section** de la source ; on scindera en
  sous-fichiers si un fichier devient trop lourd.

## Ordre de lecture

L'ordre suit les **dépendances** (prérequis), pas une montée en difficulté : tous les
documents sont de niveau avancé. Le préfixe numérique = ordre de lecture.

| # | Document | Section source | Concepts | Niveau dominant | Statut |
|---|---|---|---|---|---|
| 01 | [Fondations probabilistes](01_fondations.md) | 0 | 0.1–0.4 | base→inter | ✅ rédigé |
| 02 | [Les lois de probabilité](02_lois_de_probabilite.md) | 1 | 1.1–1.7 | base→avancé | ✅ rédigé |
| 03 | [Inférence fréquentiste](03_inference_frequentiste.md) | 2 | 2.1–2.10 | base→avancé | ✅ rédigé |
| 04 | [Inférence bayésienne](04_inference_bayesienne.md) | 3 | 3.1–3.3 | avancé | ✅ rédigé |
| 05 | [Biais cognitifs démontés](05_biais_cognitifs.md) | 7 | 7.1–7.3 | base→inter | ✅ rédigé |
| 06 | [Tests appliqués — Phase 1](06_tests_phase1.md) | 4 | 4.1–4.6 | inter→avancé | ✅ rédigé |
| 07 | [Apprentissage automatique](07_apprentissage_automatique.md) | 5 | 5.1–5.14 | base→avancé | ✅ rédigé |
| 08 | [Cascade binaire (n-grammes)](08_cascade_ngrammes.md) | 6 | 6.1–6.4 | base→avancé | ✅ rédigé |
| 09 | [Données & méthodologie](09_donnees_methodologie.md) | 8 | 8.1–8.4 | base→inter | ✅ rédigé |
| 10 | [Outils & écosystème](10_outils_ecosysteme.md) | 9 | annexe | base→inter | ✅ rédigé |

### Renvois inter-sections à connaître

Le regroupement « 1 fichier = 1 section » crée trois petits cycles de prérequis,
traités par des **liens avant** explicites :

- §7.1 (mythe du numéro en retard) s'appuie sur §6.4 (convergence ≠ rappel), lu plus tard.
- §7.3 (illusion de motif) s'appuie sur §5.14 (le « mirage » du sur-apprentissage).

## Convention d'export Word

On garde le `.md` intact et on crée le `.docx` **en plus**. L'export passe par le script
[`_export_docx.ps1`](_export_docx.ps1), qui :

1. lance Pandoc avec le modèle aéré [`_gabarit_aere.docx`](_gabarit_aere.docx) (Calibri 11,
   titres bleus, interligne 1,2, espacements) ;
2. injecte une **table des matières statique cliquable** (liens internes, pas de champ
   Word → aucun message « update fields » à l'ouverture).

```powershell
& "docs_formatifs\_export_docx.ps1" -Name "02_lois_de_probabilite"
```

> Ne pas écrire de TOC manuelle dans le `.md` (le script la génère) et garder un LaTeX
> standard (éviter `\dbinom`/`\tbinom` → utiliser `\binom`).
