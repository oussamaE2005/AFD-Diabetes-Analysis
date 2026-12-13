"""
Projet : Analyse Factorielle Discriminante des profils de progression du diabete

Etudiants :
    Oussama EL HICHAMI
    Abdelaali SALTANI

Encadrant :
    Rachid FAKHAR

Master SIIA
Faculte Polydisciplinaire de Khouribga

Execution :
    python src/analyse_afd.py
"""

# ============================================================
# 1. IMPORTATION DES BIBLIOTHEQUES
# ============================================================

from pathlib import Path
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("TkAgg")

import matplotlib.pyplot as plt

from sklearn.datasets import load_diabetes

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis
)

from sklearn.decomposition import PCA

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)


# ============================================================
# 2. CONFIGURATION DU PROJET
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
FIGURES_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"

for folder in [DATA_DIR, FIGURES_DIR, RESULTS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# Configuration de Matplotlib

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white"
})


# Couleurs des groupes

COLORS = [
    "#007F86",
    "#72B8B5",
    "#DB7954"
]

LABELS = [
    "Faible",
    "Intermediaire",
    "Elevee"
]


# ============================================================
# 3. FONCTION D'AFFICHAGE DES GRAPHIQUES
# ============================================================

def save(name, title):
    """
    Enregistre le graphique en PNG et l'affiche.

    Le programme attend la fermeture de la fenetre
    avant de passer au graphique suivant.
    """

    plt.title(
        title,
        loc="left",
        fontweight="bold",
        color="#17324D",
        pad=10
    )

    plt.tight_layout()

    # Chemin du graphique
    file_path = FIGURES_DIR / f"{name}.png"

    # Enregistrement PNG
    plt.savefig(
        file_path,
        dpi=150,
        facecolor="white",
        bbox_inches="tight"
    )

    print(f"\nGraphique enregistre : {name}.png")
    print("Fermez la fenetre pour afficher le suivant.")

    # Affichage interactif
    plt.show(block=True)

    # Fermeture apres affichage
    plt.close()


# ============================================================
# 4. CHARGEMENT DES DONNEES
# ============================================================

print("\n" + "=" * 60)
print("PROJET AFD - ANALYSE DES PROFILS DIABETIQUES")
print("=" * 60)

print("\n[1] Chargement des donnees...")

raw = load_diabetes(
    as_frame=True,
    scaled=False
)

X = raw.data.copy()
target = raw.target.copy()

print("Nombre de patients :", len(X))
print("Nombre de variables :", X.shape[1])


# ============================================================
# 5. CONSTRUCTION DES TROIS CLASSES
# ============================================================

print("\n[2] Construction des classes...")

q1, q2 = np.quantile(
    target,
    [1 / 3, 2 / 3]
)

y = pd.Series(
    np.where(
        target <= q1,
        0,
        np.where(target <= q2, 1, 2)
    ),
    name="classe"
)

print("Premier seuil :", round(q1, 2))
print("Deuxieme seuil :", round(q2, 2))

print("\nRepartition des groupes :")
print(y.value_counts().sort_index())


# ============================================================
# 6. EXPORTATION DES DONNEES CSV
# ============================================================

print("\n[3] Exportation des donnees...")

df = X.copy()

df["progression_1_an"] = target
df["classe"] = y

df.to_csv(
    DATA_DIR / "diabetes_442.csv",
    index=False
)

print("Dataset CSV enregistre.")


# ============================================================
# 7. SEPARATION ENTRAINEMENT / TEST
# ============================================================

print("\n[4] Separation des donnees...")

Xtr, Xte, ytr, yte = train_test_split(
    X,
    y,
    test_size=0.25,
    stratify=y,
    random_state=42
)

train_ids = Xtr.index
test_ids = Xte.index

pd.DataFrame({
    "index_original": train_ids,
    "classe": ytr.values
}).to_csv(
    DATA_DIR / "train_indices.csv",
    index=False
)

pd.DataFrame({
    "index_original": test_ids,
    "classe": yte.values
}).to_csv(
    DATA_DIR / "test_indices.csv",
    index=False
)

print("Patients entrainement :", len(Xtr))
print("Patients test :", len(Xte))


# ============================================================
# 8. MODELE AFD
# ============================================================

print("\n[5] Entrainement du modele AFD...")

pipe = make_pipeline(
    StandardScaler(),
    LinearDiscriminantAnalysis()
)

pipe.fit(Xtr, ytr)

pred = pipe.predict(Xte)

lda = pipe.named_steps[
    "lineardiscriminantanalysis"
]

scaler = pipe.named_steps[
    "standardscaler"
]

Ztr = lda.transform(
    scaler.transform(Xtr)
)

print("Modele AFD entraine avec succes.")


# ============================================================
# 9. VALIDATION CROISEE
# ============================================================

print("\n[6] Validation croisee...")

cv = cross_val_score(
    pipe,
    X,
    y,
    cv=StratifiedKFold(
        5,
        shuffle=True,
        random_state=42
    ),
    scoring="balanced_accuracy"
)

print("Scores :", np.round(cv, 4))
print("Moyenne :", round(cv.mean(), 4))


# ============================================================
# 10. EVALUATION DU MODELE
# ============================================================

print("\n[7] Evaluation du modele...")

cm = confusion_matrix(yte, pred)

accuracy = accuracy_score(yte, pred)

balanced_accuracy = balanced_accuracy_score(
    yte,
    pred
)

f1 = f1_score(
    yte,
    pred,
    average="macro"
)

print("\nRESULTATS AFD")
print("-" * 40)

print("Accuracy :", round(accuracy, 4))

print(
    "Balanced accuracy :",
    round(balanced_accuracy, 4)
)

print("F1 macro :", round(f1, 4))

print("\nMatrice de confusion :")
print(cm)


# ============================================================
# 11. EXPORTATION DES RESULTATS
# ============================================================

print("\n[8] Exportation des resultats...")

metrics = {
    "dataset": "sklearn.datasets.load_diabetes(scaled=False)",
    "observations": len(X),
    "variables": list(X.columns),
    "seuils_terciles": [
        float(q1),
        float(q2)
    ],
    "effectifs_classes": (
        y.value_counts()
        .sort_index()
        .to_dict()
    ),
    "train": len(Xtr),
    "test": len(Xte),
    "accuracy": accuracy,
    "balanced_accuracy": balanced_accuracy,
    "f1_macro": f1,
    "lda_explained_variance_ratio": (
        lda.explained_variance_ratio_.tolist()
    ),
    "cv_balanced_accuracy": cv.tolist(),
    "cv_mean": cv.mean(),
    "cv_std": cv.std(),
    "confusion_matrix": cm.tolist()
}

with open(
    RESULTS_DIR / "metrics.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        metrics,
        f,
        indent=2,
        ensure_ascii=False,
        default=float
    )


# Predictions sur le test

pd.DataFrame({
    "index_original": test_ids,
    "classe_reelle": yte.values,
    "classe_predite": pred
}).to_csv(
    RESULTS_DIR / "predictions_test.csv",
    index=False
)


# Coefficients AFD

pd.DataFrame({
    "variable": X.columns,
    "axe_1": lda.scalings_[:, 0],
    "axe_2": lda.scalings_[:, 1]
}).to_csv(
    RESULTS_DIR / "coefficients_afd.csv",
    index=False
)


# Validation croisee

pd.DataFrame({
    "pli": range(1, 6),
    "balanced_accuracy": cv
}).to_csv(
    RESULTS_DIR / "validation_croisee.csv",
    index=False
)


# Rapport de classification

with open(
    RESULTS_DIR / "classification_report.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write(
        classification_report(
            yte,
            pred,
            target_names=LABELS,
            zero_division=0
        )
    )

print("Resultats exportes avec succes.")


# ============================================================
# 12. VISUALISATIONS MATPLOTLIB
# ============================================================

print("\n[9] Generation des graphiques...")
print("14 graphiques seront affiches successivement.")


# ------------------------------------------------------------
# FIGURE 1 : DISTRIBUTION DE LA PROGRESSION
# ------------------------------------------------------------

plt.figure(figsize=(8, 4))

plt.hist(
    target,
    bins=22,
    color=COLORS[0],
    edgecolor="white"
)

plt.axvline(
    q1,
    color=COLORS[2],
    linestyle="--",
    label=f"T1 = {q1:.1f}"
)

plt.axvline(
    q2,
    color="#17324D",
    linestyle="--",
    label=f"T2 = {q2:.1f}"
)

plt.legend()
plt.xlabel("Progression a un an")
plt.ylabel("Nombre de patients")

save(
    "01_distribution",
    "Distribution de la progression"
)


# ------------------------------------------------------------
# FIGURE 2 : REPARTITION DES CLASSES
# ------------------------------------------------------------

plt.figure(figsize=(8, 4))

plt.bar(
    LABELS,
    y.value_counts().sort_index().values,
    color=COLORS
)

plt.ylabel("Nombre de patients")

save(
    "02_classes",
    "Repartition des classes"
)


# ------------------------------------------------------------
# FIGURE 3 : MATRICE DE CORRELATION
# ------------------------------------------------------------

plt.figure(figsize=(8, 4))

plt.imshow(
    X.corr(),
    cmap="BrBG",
    vmin=-1,
    vmax=1
)

plt.xticks(
    range(10),
    X.columns,
    rotation=45
)

plt.yticks(
    range(10),
    X.columns
)

plt.colorbar()

save(
    "03_correlations",
    "Correlations des variables"
)


# ------------------------------------------------------------
# FIGURES 4 ET 5 : IMC ET S5
# ------------------------------------------------------------

for name, col in [
    ("04_imc", "bmi"),
    ("05_s5", "s5")
]:

    plt.figure(figsize=(8, 4))

    for k in range(3):

        plt.hist(
            X.loc[y == k, col],
            bins=16,
            alpha=0.55,
            label=LABELS[k]
        )

    plt.legend()
    plt.xlabel(col)
    plt.ylabel("Nombre de patients")

    save(
        name,
        f"Distribution de {col} par classe"
    )


# ------------------------------------------------------------
# FIGURE 6 : PROFILS MOYENS
# ------------------------------------------------------------

means = X.groupby(y).mean()

meansz = (
    means - X.mean()
) / X.std()

plt.figure(figsize=(9, 4))

meansz.T.plot(
    kind="bar",
    ax=plt.gca(),
    color=COLORS
)

plt.ylabel("Moyenne standardisee")
plt.legend(LABELS)

save(
    "06_profils",
    "Profils moyens standardises"
)


# ------------------------------------------------------------
# FIGURE 7 : PROJECTION AFD
# ------------------------------------------------------------

plt.figure(figsize=(8, 4))

plt.scatter(
    Ztr[:, 0],
    Ztr[:, 1],
    c=np.array(COLORS)[ytr.to_numpy()],
    s=20,
    alpha=0.7
)

plt.xlabel("Axe discriminant 1")
plt.ylabel("Axe discriminant 2")

save(
    "07_projection_afd",
    "Projection des patients par AFD"
)


# ------------------------------------------------------------
# FIGURE 8 : IMPORTANCE DES AXES
# ------------------------------------------------------------

plt.figure(figsize=(8, 4))

plt.bar(
    ["Axe 1", "Axe 2"],
    lda.explained_variance_ratio_,
    color=COLORS[:2]
)

plt.ylim(0, 1)
plt.ylabel("Importance relative")

save(
    "08_axes",
    "Importance des axes discriminants"
)


# ------------------------------------------------------------
# FIGURE 9 : COEFFICIENTS AFD
# ------------------------------------------------------------

plt.figure(figsize=(9, 4))

pd.DataFrame(
    lda.scalings_[:, :2],
    index=X.columns,
    columns=["Axe 1", "Axe 2"]
).plot.bar(
    ax=plt.gca(),
    color=COLORS[:2]
)

plt.ylabel("Coefficient")

save(
    "09_coefficients",
    "Coefficients des axes discriminants"
)


# ------------------------------------------------------------
# FIGURE 10 : MATRICE DE CONFUSION
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 4))

ConfusionMatrixDisplay(
    cm,
    display_labels=LABELS
).plot(
    ax=ax,
    cmap="Blues",
    colorbar=False
)

save(
    "10_confusion",
    "Matrice de confusion"
)


# ------------------------------------------------------------
# FIGURE 11 : VALIDATION CROISEE
# ------------------------------------------------------------

plt.figure(figsize=(8, 4))

plt.bar(
    range(1, 6),
    cv,
    color=COLORS[0]
)

plt.axhline(
    cv.mean(),
    color=COLORS[2],
    linestyle="--"
)

plt.ylim(0, 1)
plt.xlabel("Pli de validation")
plt.ylabel("Balanced accuracy")

save(
    "11_validation",
    "Validation croisee stratifiee"
)


# ------------------------------------------------------------
# FIGURE 12 : RAPPEL PAR GROUPE
# ------------------------------------------------------------

plt.figure(figsize=(8, 4))

recalls = (
    np.diag(cm) / cm.sum(axis=1)
)

plt.bar(
    LABELS,
    recalls,
    color=COLORS
)

plt.ylim(0, 1)
plt.ylabel("Rappel")

save(
    "12_rappels",
    "Rappel par groupe"
)


# ------------------------------------------------------------
# FIGURE 13 : IMC ET PROGRESSION
# ------------------------------------------------------------

plt.figure(figsize=(8, 4))

plt.scatter(
    target,
    X["bmi"],
    c=np.array(COLORS)[y.to_numpy()],
    s=20,
    alpha=0.7
)

plt.xlabel("Progression")
plt.ylabel("IMC")

save(
    "13_imc_progression",
    "IMC et progression"
)


# ------------------------------------------------------------
# FIGURE 14 : PROJECTION ACP
# ------------------------------------------------------------

Zp = PCA(
    n_components=2
).fit_transform(
    StandardScaler().fit_transform(X)
)

plt.figure(figsize=(8, 4))

plt.scatter(
    Zp[:, 0],
    Zp[:, 1],
    c=np.array(COLORS)[y.to_numpy()],
    s=20,
    alpha=0.7
)

plt.xlabel("Composante principale 1")
plt.ylabel("Composante principale 2")

save(
    "14_acp",
    "Projection ACP exploratoire"
)


# ============================================================
# 13. FIN DU PROGRAMME
# ============================================================

print("\n" + "=" * 60)
print("ANALYSE TERMINEE AVEC SUCCES")
print("=" * 60)

print("\nNombre de graphiques generes : 14")

print(
    "Exactitude test :",
    round(metrics["accuracy"], 4)
)

print(
    "CV moyenne :",
    round(metrics["cv_mean"], 4)
)

print("\nTous les graphiques sont dans :")
print(FIGURES_DIR)

print("\nTous les resultats sont dans :")
print(RESULTS_DIR)

print("\nProjet AFD termine.")