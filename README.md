# Analyse factorielle discriminante des profils de progression du diabete

**Projet SIIA 2026-2027** | Oussama EL HICHAMI et Abdelaali SALTANI | Encadrant : Rachid FAKHAR

## Objectif
Etudier par analyse factorielle discriminante (AFD/LDA) trois groupes **statistiques de progression a un an** parmi 442 patients deja diabetiques. Ces groupes sont definis par les terciles de la cible continue et **ne sont pas des diagnostics cliniques**.

## Structure
```text
afd-diabete/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── diabetes_442.csv          # Donnees source + progression + classe
│   ├── train_indices.csv         # Identifiants du split apprentissage
│   └── test_indices.csv          # Identifiants du split test
├── src/
│   └── analyse_afd.py           # Script integral reproductible
├── figures/                     # 14 graphiques generes
├── results/
│   ├── metrics.json
│   ├── predictions_test.csv
│   ├── coefficients_afd.csv
│   ├── validation_croisee.csv
│   └── classification_report.txt
└── docs/
    └── README.md                # Lien vers le rapport PDF final
```

## Installation sous Windows (PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/analyse_afd.py
```

Sous Linux/macOS : `source .venv/bin/activate` puis les deux dernieres commandes.

## Methode
1. Charger le dataset `sklearn.datasets.load_diabetes(as_frame=True, scaled=False)`.
2. Construire les trois classes avec les terciles de progression (`<= T1`, `T1 < y <= T2`, `> T2`).
3. Faire une separation stratifiee 75/25 (`random_state=42`).
4. Ajuster `StandardScaler` et `LinearDiscriminantAnalysis` **sur l'entrainement seulement**.
5. Evaluer sur le test : exactitude, exactitude equilibree, F1 macro et matrice de confusion.
6. Effectuer une validation croisee stratifiee 5 plis avec une pipeline complete.
7. Exporter les resultats CSV/JSON et les figures PNG.

## Resultats attendus (scikit-learn 1.5.1)
- 442 patients, 10 variables explicatives.
- Exactitude test : environ **0,6036**.
- Exactitude equilibree test : environ **0,6036**.
- Exactitude equilibree moyenne en validation croisee : environ **0,5740**.

## Provenance et usage
Le dataset est livre par scikit-learn, `load_diabetes`, derive d'une etude de patients diabetiques. Documentation : https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html

Les classes sont creees a des fins pedagogiques. Aucune decision medicale ne doit etre prise a partir de ce projet.

## GitHub : premier depot
```powershell
git init
git add .
git commit -m "Projet AFD diabete : donnees, scripts et resultats"
git branch -M main
git remote add origin https://github.com/VOTRE_COMPTE/VOTRE_DEPOT.git
git push -u origin main
```
Remplacer l'URL d'exemple par celle du depot que vous creez. Si le depot est deja clone, copiez simplement les fichiers, puis `git add .`, `git commit` et `git push`.
