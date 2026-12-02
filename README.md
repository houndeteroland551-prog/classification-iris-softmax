# Classification Iris avec la régression Softmax

## Présentation

Ce projet met en œuvre un modèle de **régression logistique multinomiale (Softmax)** afin de classifier des fleurs d'iris selon leur espèce, à partir de mesures de leurs pétales.

L'objectif est de comprendre les principales étapes d'un modèle de classification : préparation des données, calcul des probabilités avec Softmax, fonction de coût, gradients et descente de gradient.

## Contenu du dépôt

- `Test_V3.ipynb` : notebook Jupyter contenant l'analyse exploratoire, la préparation des données, l'implémentation du modèle, son entraînement et son évaluation.
- `iris.csv` : jeu de données utilisé par le notebook (150 observations et 5 colonnes).

## Données utilisées

Le fichier `iris.csv` contient les variables suivantes :

| Variable | Description |
|---|---|
| `sepal_length` | Longueur du sépale |
| `sepal_width` | Largeur du sépale |
| `petal_length` | Longueur du pétale |
| `petal_width` | Largeur du pétale |
| `species` | Espèce de la fleur |

Les trois classes étudiées sont `setosa`, `versicolor` et `virginica`.

Dans le modèle, les variables `petal_length` et `petal_width` sont utilisées pour entraîner le classificateur et représenter les frontières de décision.

## Méthodologie

Le notebook suit les étapes suivantes :

1. Importation et exploration du jeu de données.
2. Visualisation des relations entre les variables et les espèces.
3. Séparation des données en ensembles d'entraînement et de test.
4. Standardisation des variables et préparation des étiquettes en *one-hot encoding*.
5. Implémentation de la régression Softmax avec NumPy.
6. Entraînement par descente de gradient.
7. Évaluation à l'aide de l'accuracy et d'une matrice de confusion.
8. Visualisation des courbes d'apprentissage et des frontières de décision.

Le découpage entraînement/test utilise une graine aléatoire fixée (`42`) pour rendre le résultat reproductible.

## Résultats

Selon la conclusion du notebook, le modèle obtient environ :

- **95 % d'accuracy sur l'ensemble d'entraînement** ;
- **97 % d'accuracy sur l'ensemble de test**.

La classe `setosa` est parfaitement séparée dans l'expérience. La principale confusion concerne `versicolor` et `virginica`.

**Limite :** l'ensemble de test ne contient que 30 fleurs ; une seule prédiction incorrecte peut donc modifier sensiblement le pourcentage d'accuracy.

## Installation et exécution

### Prérequis

- Python 3
- Jupyter Notebook ou JupyterLab
- Les bibliothèques Python suivantes :
  - `numpy`
  - `pandas`
  - `matplotlib`

Installez les dépendances avec :

```bash
python -m pip install numpy pandas matplotlib notebook
```

### Lancer le projet

1. Téléchargez ou clonez ce dépôt.
2. Placez `Test_V3.ipynb` et `iris.csv` dans le même dossier.
3. Ouvrez un terminal dans ce dossier et lancez :

```bash
jupyter notebook
```

4. Ouvrez `Test_V3.ipynb` puis exécutez les cellules dans l'ordre.

Le notebook charge le jeu de données avec `pd.read_csv("iris.csv")` : il est donc important de conserver le fichier CSV dans le même dossier que le notebook.

## Membres du groupe

- AHOUNOU Colombe
- AROUNA Abdoul Amidou
- DAVID Sandrien
- HOUNDETE O. Roland
