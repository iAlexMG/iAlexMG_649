# Étape 0 — Mise en place (script de narration FR)

> Script vidéo / tutoriel de l'Étape 0 du projet **iAlexMG** (analyse de l'aléa du
> Lotto 6/49). Il raconte le déroulé **réel** — y compris les pièges rencontrés et
> la façon dont on les a corrigés. C'est volontaire : montrer le débogage est plus
> formateur (et plus crédible en portfolio) qu'un parcours « trop lisse ».
>
> Environnement réel : **Windows 10**, **Anaconda**, **PyCharm**, terminal
> **PowerShell** (env conda `lotto649_alex`). Dépôt GitHub : **`iAlexMG_649`** (privé).

---

## Plan de match global (l'agenda de la série)

- **Étape 0 — Mise en place** : archive, arborescence, env conda, git + GitHub, `config.py`, plan de travail.
- **Phase 0 — Chargement & validation** : loader CSV → données propres + rapport de validation.
- **Phase 1 — Tests statistiques (le cœur)** : 6 tests, un à la fois
  1. Fréquences · binomiale · χ² d'uniformité · puissance
  2. Gaps vs géométrique → mythe du numéro en retard
  3. Le numéro « en avance » (séries consécutives)
  4. Indépendance (runs, ACF, Ljung-Box)
  5. Combinaisons (somme exacte, parité hypergéométrique, z-test de la moyenne)
  6. Investigation d'anomalie
- **Phase 2 — ML/DL comme preuve empirique** : 2.1 features + baselines · 2.2 MLP + importance · 2.3 LSTM (la punchline) · 2.4 Bayésien · 2.5 synthèse.
- **Phase 3 — Synthèse vidéo** : figures HD + scripts narratifs FR + EN.

**Le fil rouge :** on ne cherche pas à *prédire* les numéros (impossible pour un
tirage indépendant). On teste rigoureusement si l'historique est **distinguable
d'un pur hasard uniforme** — et on quantifie à quel point on ne peut pas le
distinguer. On démonte au passage le **mythe du numéro en retard** et la **mythe du numéro en avance**.

---

## ▶️ Objectif de l'Étape 0

Poser des **fondations propres** : données copiées, squelette de dossiers,
environnement Python reproductible, dépôt git/GitHub vivant, et l'**objet de config
paramétrable** qui pilotera tout le pipeline.

**Artefacts livrables :** arborescence complète · `config.py` testable · plan de travail
versionné · premier commit poussé sur GitHub.

**Point de contrôle visé :** `single_draw_probability ≈ 0.1224` et
`python -c "from src.config import LOTTO_649"` qui fonctionne.

---

## 0.1 — Copier les données depuis le projet voisin

On regarde d'abord ce que contient l'`archive/` du projet de référence, puis on
copie **uniquement** le CSV + la licence (le pipeline ne lit que ce fichier).

```powershell
Get-ChildItem ..\projet_de_reference\archive\
New-Item -ItemType Directory -Force .\archive
Copy-Item ..\projet_de_reference\archive\lotto_649_complete.csv .\archive\
Copy-Item ..\projet_de_reference\archive\LICENSE .\archive\ -ErrorAction SilentlyContinue
Get-Content .\archive\lotto_649_complete.csv -TotalCount 5
```

> Format à retenir pour le loader (Phase 0) : `Date` (« Month Day, Year »),
> `Num1..Num6`, `Bonus`.

---

## 0.2 — Créer l'arborescence

```powershell
$dirs = "data\processed","src\acquisition","src\stats","src\features","src\models","notebooks","figures","reports","tests"
$dirs | ForEach-Object { New-Item -ItemType Directory -Force $_ }
"src","src\acquisition","src\stats","src\features","src\models","tests" | ForEach-Object { New-Item -ItemType File -Force "$_\__init__.py" }
```

**Pourquoi des `__init__.py` ?** En mode classique, Python ne considère un
dossier comme **package importable** que s'il contient un `__init__.py` (même
vide). Sans lui, `import src.config` échoue. Depuis Python 3.3 il existe les
*namespace packages* sans `__init__.py`, mais ça crée des cas tordus (surtout avec
pytest) → on met les `__init__.py` partout, c'est la convention propre.

---

## 0.3 — L'environnement conda

```powershell
conda create -n lotto649_alex python=3.12 -y
conda activate lotto649_alex
conda install -y pandas numpy scipy matplotlib seaborn scikit-learn pyarrow openpyxl pytest
```

> **PyTorch plus tard** (Phase 2), via pip, avec la précaution OpenMP Windows
> (`KMP_DUPLICATE_LIB_OK=TRUE` avant d'importer torch). On garde l'env minimal ici.

**PyCharm :** pointer l'interpréteur sur l'env (*Settings → Project → Python
Interpreter → Add → Conda Environment → Existing* → `lotto649_alex`) et marquer la
**racine** du projet comme *Sources Root* (clic droit → *Mark Directory as →
Sources Root*).

---

## 0.4 — Git + `.gitignore` + GitHub

Dépôt local :

```powershell
git init
git branch -M main
```

** Ce que font ces deux commandes :** `git init` crée/ré-initialise le dépôt
local (dossier `.git/`, la « mémoire » de git) ; `git branch -M main` renomme la
branche courante en `main` (standard moderne, ce qu'attend GitHub).

`.gitignore` (à la racine) — exclure le généré, **garder `archive/`** :

```gitignore
data/processed/
__pycache__/
.pytest_cache/
.idea/
*.pyc
.venv/
env/
*.docx
~$*
```


> 🪤 **Piège vécu :** `gh` n'était **pas installé**. Deux issues possibles :
> - installer GitHub CLI : `winget install --id GitHub.cli` (puis **rouvrir le
>   terminal** pour rafraîchir le PATH), `gh auth login` ;
> - ou voie **web** : créer le repo vide `iAlexMG_649` sur github.com, puis
>   `git remote add origin <url>` → `git push -u origin main`.

**Ordre qui compte (modèle mental git en 3 zones) :** fichiers → `git add`
(staging) → `git commit` (historique local) → `git push` (GitHub). On **commit
avant** de créer/pousser le distant — on ne pousse que ce qui est commité.

---

## 0.5 — `pyproject.toml`, plan de travail, `README.md`, `config.py`

> 🪤 **Piège vécu :** le **contenu d'un fichier** s'écrit **dans le fichier**
> (éditeur PyCharm : clic droit → *New → File*), **pas** dans le terminal. Coller
> `[tool.pytest.ini_options]` dans le terminal → « n'est pas reconnu comme commande ».

> 🪤 **Piège vécu :** PyCharm avait nommé le fichier `pyproject.toml.py` (extension
> `.py` en trop) → il lisait le TOML comme du Python. Correction : *Refactor →
> Rename* en `pyproject.toml`.

**`pyproject.toml`** (racine) :

```toml
[tool.pytest.ini_options]
pythonpath = ["."]
```

**Le plan de travail** : un plan de match **vivant** (cases à cocher par phase/étape, avec
l'artefact livrable). On l'a fait en **Markdown** (versionné, diffable), *pas* en
Word.

**`README.md`** — bilingue FR/EN, qui **crédite la source** : dataset Kaggle
« Lotto 6/49 Historical Dataset (1982-2025) » par **markkruger**, **licence MIT**.

**`src/config.py`** — l'objet de config central, paramétrable (pour basculer un
jour sur Québec 49 en changeant un seul objet) :

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class GameConfig:
    name: str
    n_balls: int
    n_drawn: int

    @property
    def single_draw_probability(self) -> float:
        return self.n_drawn / self.n_balls


LOTTO_649 = GameConfig(name="Lotto 6/49", n_balls=49, n_drawn=6)
```

> 🪤 **Piège vécu :** au premier jet, la propriété renvoyait `6/49` **codé en dur**.
> Numériquement correct, mais ça **casse la paramétrabilité** : `GameConfig(...,
> n_balls=49, n_drawn=49)` aurait quand même renvoyé 0.1224 — config mensongère.
> La bonne version `return self.n_drawn / self.n_balls` **recalcule** depuis les
> champs de chaque instance. C'est tout l'intérêt d'une **propriété calculée**.

>  `@dataclass(frozen=True)` rend l'objet **immutable** : personne ne peut
> modifier la config par accident en cours de pipeline.

**Vérification (point de contrôle) :**

```powershell
python -c "from src.config import LOTTO_649; print(LOTTO_649.single_draw_probability)"
# attendu : 0.12244897959183673
```

---

## 0.6 — Premier commit + push

```powershell
git add .
git commit -m "Étape 0: project scaffold + config + plan"
git push -u origin main
```

---

##  Ménage & rigueur git (vécu en route)

**`.idea/` était suivi par git.** Règle d'or : `.gitignore` n'ignore que les
fichiers **pas encore suivis**. `.idea/` ayant été commité avant l'ajout au
`.gitignore`, il fallait le dé-suivre **sans le supprimer du disque** :

```powershell
git rm -r --cached .idea/
git rm --cached "*.docx"   # fichiers Word de travail
git add -A
git commit -m "Clean up: stop tracking .idea/ and Word files"
```

**Purge d'un fichier privé de tout l'historique.** Le document d'énoncé
(`enonce_prive.md`) ne devait jamais finir sur GitHub. Le retirer
« maintenant » ne suffit pas : git garde la mémoire du passé. Il a fallu
**réécrire l'historique** :

```powershell
# 1) arrêter de le suivre + l'ignorer
git rm --cached enonce_prive.md
# (+ ligne enonce_prive.md dans .gitignore) puis commit
# 2) purger de TOUT l'historique
pip install git-filter-repo
git filter-repo --path enonce_prive.md --invert-paths --force
# 3) filter-repo retire le remote → le rebrancher, puis force-push
git remote add origin https://github.com/iAlexMG/iAlexMG_649.git
git push origin --force --all
# 4) vérifier : doit être VIDE
git log --oneline --all -- enonce_prive.md
```

>  Sûr ici car repo **privé + solo** (personne n'avait cloné). À éviter sur un
> repo partagé sans prévenir l'équipe (réécriture d'historique = force-push).

**Dossiers vides absents de GitHub.** Git ne versionne **que des fichiers**, jamais
des dossiers vides. Pour faire apparaître `figures/`, `notebooks/`, `reports/`,
`data/`, on a posé des fichiers placeholders `.gitkeep` :

```powershell
New-Item -ItemType File figures\.gitkeep, notebooks\.gitkeep, reports\.gitkeep, data\.gitkeep
git add -A
git commit -m "Add .gitkeep placeholders for empty folders"
git push
```

> 🪤 **Piège vécu :** `New-Item` est une commande **PowerShell**. Lancée par erreur
> dans un terminal **CMD**, elle échoue (« n'est pas reconnu »). Équivalent CMD :
> `type nul > figures\.gitkeep`.

> 🪤 **Piège vécu :** après `filter-repo` + rebranchement du remote, le lien de
> suivi `main → origin/main` était perdu → `git push` nu échoue. Correction :
> `git push --set-upstream origin main` (une fois).

---

##  Bilan de l'Étape 0

- Données copiées · arborescence · env conda `lotto649_alex`.
- `config.py` avec **propriété calculée** (retargetable Québec 49), `frozen=True`.
- plan de travail, `README.md` bilingue (crédit MIT), `pyproject.toml`.
- Repo GitHub `iAlexMG_649` privé, **historique propre** (fichier privé purgé).
- Compétences git solides : `--cached`, `.gitignore` vs fichiers déjà suivis,
  réécriture d'historique (`filter-repo`), `--set-upstream`, `.gitkeep`.

**Point de contrôle atteint :** `single_draw_probability = 0.12244897959183673`. 

 Suite : **Phase 0 — Chargement & validation** (loader CSV + le piège de parsing
de date qui attend au tournant).
