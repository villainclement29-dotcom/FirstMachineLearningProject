# Olympic Medals Prediction - Machine Learning Project

## Contexte du projet

Projet de **Machine Learning supervisé** visant a predire le nombre de medailles olympiques qu'une equipe nationale remportera, en se basant sur des donnees historiques (1964-2016). Ce projet illustre une demarche complete de Data Science : de l'exploration des donnees jusqu'a l'evaluation du modele.

## Objectif

Construire un modele de **regression lineaire** capable d'estimer le nombre de medailles qu'un pays obtiendra aux Jeux Olympiques, a partir de variables comme le nombre d'athletes envoyes et les performances passees.

## Dataset

| Colonne | Description |
|---------|-------------|
| `team` | Code du pays (ex: FRA, USA) |
| `country` | Nom complet du pays |
| `year` | Annee des Jeux Olympiques |
| `athletes` | Nombre d'athletes dans la delegation |
| `age` | Age moyen des athletes |
| `prev_medals` | Medailles obtenues aux JO precedents |
| `medals` | Nombre de medailles (variable cible) |

**Source** : Donnees historiques des equipes olympiques (1964-2016), couvrant plus de 200 pays.

## Pipeline Data Science

### 1. Exploration & Analyse des donnees (EDA)
- Chargement et inspection du dataset (`pandas`)
- Analyse de correlation pour identifier les variables les plus predictives
- Visualisation des relations entre variables avec `seaborn` (scatter plots, regression lineaire, histogrammes)
- **Insight cle** : forte correlation entre `athletes` / `prev_medals` et le nombre de medailles

### 2. Nettoyage des donnees
- Detection et suppression des valeurs manquantes (NaN)
- Selection des features pertinentes basee sur l'analyse de correlation
- Suppression de `prev_3_medals` (apport predictif marginal)

### 3. Preparation des donnees
- **Split temporel** : entrainement sur les donnees avant 2012, test sur 2012+
- Ce choix de split simule un scenario reel de prediction future (pas de data leakage)
- Features retenues : `athletes`, `prev_medals`
- Variable cible : `medals`

### 4. Modelisation
- Algorithme : **Linear Regression** (`scikit-learn`)
- Entrainement sur le jeu d'entrainement
- Prediction sur le jeu de test

### 5. Post-traitement des predictions
- Remplacement des predictions negatives par 0 (contrainte metier)
- Arrondi a l'entier le plus proche (les medailles sont discretes)

### 6. Evaluation du modele
- **Metrique** : Mean Absolute Error (MAE)
- Analyse des erreurs par equipe (error ratio)
- Visualisation predictions vs valeurs reelles
- Analyse specifique par pays (USA, France, Inde)

## Stack technique

| Outil | Usage |
|-------|-------|
| **Python 3** | Langage principal |
| **Pandas** | Manipulation et analyse de donnees |
| **NumPy** | Calcul numerique |
| **Seaborn / Matplotlib** | Visualisation de donnees |
| **Scikit-learn** | Modelisation ML (LinearRegression, MAE) |
| **Jupyter Notebook** | Environnement de developpement interactif |

## Structure du projet

```
FirstMachineLearningProject/
├── NoteBookMedalsPrediction.ipynb   # Notebook principal (code + analyses)
├── teams.csv                        # Dataset des equipes olympiques
├── requirements.txt                 # Dependances Python
├── README.md                        # Documentation du projet
└── venv/                            # Environnement virtuel Python
```

## Installation & Execution

```bash
# Cloner le repository
git clone <repo-url>
cd FirstMachineLearningProject

# Creer et activer l'environnement virtuel
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Installer les dependances
pip install -r requirements.txt

# Lancer le notebook
jupyter notebook NoteBookMedalsPrediction.ipynb
```

## Resultats & Pistes d'amelioration

Le modele de regression lineaire fournit une premiere baseline fonctionnelle. Pistes identifiees pour ameliorer les performances :

- **Ajouter des predicteurs** : PIB du pays, investissement sportif, nombre d'epreuves participees
- **Tester d'autres algorithmes** : Random Forest, Gradient Boosting, XGBoost
- **Feature engineering** : tendances sur plusieurs editions, ratio medailles/athletes
- **Validation croisee** : implementer une cross-validation temporelle pour une evaluation plus robuste

## Competences demonstrees

- Analyse exploratoire de donnees (EDA)
- Nettoyage et preparation de donnees
- Feature selection basee sur la correlation
- Modelisation supervisee (regression)
- Evaluation de modele et analyse d'erreurs
- Visualisation de donnees
- Rigueur methodologique (split temporel pour eviter le data leakage)

## Auteur

**Clement** - Projet realise dans le cadre d'un apprentissage en Machine Learning et Data Science.
