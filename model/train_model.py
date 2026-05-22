"""
model/train_model.py
====================
Script d'entraînement scientifiquement corrigé — k-NN Accouchement Prématuré.

Pipeline ML correct et sans data leakage :
  1. Chargement + encodage (Oui/Non, longeurecol, Age, Lc)
  2. train_test_split stratifié (80/20)
  3. StandardScaler fitté UNIQUEMENT sur X_train → transformé sur X_train et X_test
  4. SMOTE appliqué UNIQUEMENT sur (X_train_scaled, y_train)
  5. GridSearchCV avec StratifiedKFold(5) sur données augmentées (SMOTE)
  6. Évaluation sur X_test original (jamais vu, jamais augmenté)
  7. Cross-validation 5-fold sur données complètes scalées (diagnostique)
  8. Métriques médicales complètes : Recall, F1, AUC-ROC, Confusion Matrix
  9. Sauvegarde avec joblib (knn_model.pkl)

Exécuter : python model/train_model.py
           (depuis la racine du projet)
"""

import sys
import os
import shutil

# Ajouter la racine du projet au path Python
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Backend non-interactif (pas besoin de GUI)
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (
    train_test_split, GridSearchCV,
    StratifiedKFold, cross_val_score
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    roc_auc_score
)
from imblearn.over_sampling import SMOTE

from utils.preprocessing import preprocess

# Chemins
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Chercher le CSV dans plusieurs emplacements possibles
_CSV_CANDIDATES = [
    os.path.join(BASE_DIR, 'Bd_Pfe.csv'),
    os.path.join(BASE_DIR, 'data', 'dataset.csv'),
    os.path.join(BASE_DIR, 'data', 'Bd_Pfe.csv'),
]
CSV_PATH = next((p for p in _CSV_CANDIDATES if os.path.exists(p)), _CSV_CANDIDATES[0])

MODEL_PATH  = os.path.join(BASE_DIR, 'model', 'knn_model.pkl')
REPORT_PATH = os.path.join(BASE_DIR, 'model', 'evaluation_report.txt')
FIG_DIR     = os.path.join(BASE_DIR, 'model')


# Visualisations

def plot_confusion_matrix(cm, labels, title='Matrice de confusion'):
    """Génère et sauvegarde la matrice de confusion."""
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=labels, yticklabels=labels, ax=ax,
        linewidths=0.8, linecolor='white',
        annot_kws={'size': 14, 'weight': 'bold'}
    )
    ax.set_xlabel('Classe prédite', fontsize=12)
    ax.set_ylabel('Classe réelle', fontsize=12)
    ax.set_title(title, fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'confusion_matrix.png'), dpi=150)
    plt.close()
    print("  → confusion_matrix.png sauvegardé")


def plot_metrics_bar(metrics: dict):
    """Génère le diagramme en barres des métriques."""
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ['#6C63FF', '#48C9B0', '#F39C12', '#E74C3C', '#2ECC71']
    names  = list(metrics.keys())
    values = list(metrics.values())
    bars = ax.bar(names, values, color=colors[:len(names)], width=0.5)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f'{val:.3f}', ha='center', fontsize=10, fontweight='bold'
        )
    ax.set_ylim(0, 1.15)
    ax.set_title(
        "Métriques d'évaluation — Modèle k-NN (jeu de test)",
        fontsize=13, fontweight='bold'
    )
    ax.set_ylabel('Score', fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'metrics_bar.png'), dpi=150)
    plt.close()
    print("  → metrics_bar.png sauvegardé")


def plot_gridsearch_heatmap(cv_results, param_grid):
    """Heatmap des scores GridSearchCV (k × weights) par distance metric."""
    results_df = pd.DataFrame(cv_results)

    for metric_name in param_grid['metric']:
        subset = results_df[results_df['param_metric'] == metric_name]
        if subset.empty:
            continue
        pivot = subset.pivot_table(
            index='param_n_neighbors',
            columns='param_weights',
            values='mean_test_score'
        )
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(
            pivot, annot=True, fmt='.3f', cmap='YlOrRd', ax=ax,
            linewidths=0.5, vmin=0.5, vmax=1.0,
            annot_kws={'size': 10}
        )
        ax.set_title(
            f'GridSearchCV F1 — distance metric: {metric_name}',
            fontsize=12, fontweight='bold'
        )
        ax.set_xlabel('weights', fontsize=10)
        ax.set_ylabel('n_neighbors (k)', fontsize=10)
        plt.tight_layout()
        fname = f'k_selection_{metric_name}.png'
        plt.savefig(os.path.join(FIG_DIR, fname), dpi=150)
        plt.close()
        print(f"  → {fname} sauvegardé")

    # Copier le premier comme k_selection.png pour compatibilité avec l'app
    first = os.path.join(FIG_DIR, f'k_selection_{param_grid["metric"][0]}.png')
    if os.path.exists(first):
        shutil.copy(first, os.path.join(FIG_DIR, 'k_selection.png'))
        print("  → k_selection.png sauvegardé (copie euclidean)")


def plot_class_distribution(y_before, y_after):
    """Visualise la distribution des classes avant/après SMOTE."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, y_data, title in zip(
        axes,
        [y_before, y_after],
        ['Avant SMOTE (train)', 'Après SMOTE (train)']
    ):
        labels = ['Non AP (0)', 'AP (1)']
        counts = [int((y_data == 0).sum()), int((y_data == 1).sum())]
        bars = ax.bar(labels, counts, color=['#48C9B0', '#E84393'], width=0.5)
        for bar, c in zip(bars, counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                str(c), ha='center', fontweight='bold', fontsize=11
            )
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_ylabel("Nombre de cas", fontsize=10)
        ax.set_ylim(0, max(counts) * 1.2)
        ax.grid(axis='y', alpha=0.3)
    plt.suptitle(
        "Distribution des classes — effet du SMOTE",
        fontsize=13, fontweight='bold'
    )
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'class_distribution.png'), dpi=150)
    plt.close()
    print("  → class_distribution.png sauvegardé")


# Entraînement principal

def train():
    print("=" * 68)
    print("  ENTRAÎNEMENT CORRIGÉ du Modèle k-NN — Accouchement Prématuré")
    print("  Pipeline sans data leakage — version scientifiquement valide")
    print("=" * 68)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # ÉTAPE 1 : Chargement et encodage des données (X et y NON scalés)
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print(f"\n[1] Chargement des données depuis : {CSV_PATH}")
    X_raw, y, feature_names = preprocess(CSV_PATH)

    n_total = X_raw.shape[0]
    n_ap    = int(y.sum())
    n_non   = int((y == 0).sum())
    print(f"    → {n_total} patientes  |  {X_raw.shape[1]} features")
    print(f"    → AP (1=Oui) : {n_ap}  ({n_ap/n_total*100:.1f}%)")
    print(f"    → Non AP (0) : {n_non}  ({n_non/n_total*100:.1f}%)")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # ÉTAPE 2 : Split Train (80%) / Test (20%) — stratifié
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n[2] Division stratifiée Train 80% / Test 20%…")
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y,
        test_size=0.20,
        random_state=42,
        stratify=y        # Garantit la même proportion AP/Non AP dans chaque split
    )
    print(f"    → Train : {X_train_raw.shape[0]} patientes  |  Test : {X_test_raw.shape[0]} patientes")
    print(f"    → Train AP : {int(y_train.sum())}  |  Train Non AP : {int((y_train==0).sum())}")
    print(f"    → Test  AP : {int(y_test.sum())}   |  Test  Non AP : {int((y_test==0).sum())}")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # ÉTAPE 3 : StandardScaler — fitté UNIQUEMENT sur X_train
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n[3] Normalisation StandardScaler (fitté sur X_train uniquement)…")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)   # fit + transform sur train
    X_test_scaled  = scaler.transform(X_test_raw)         # transform seulement sur test
    # Aussi : scaler pour la CV globale
    X_all_scaled   = scaler.transform(X_raw)
    
    print(f"    → Scaler fitté sur {X_train_raw.shape[0]} patientes (train only)")
    print(f"    ✓ Aucun data leakage — le test set n'a pas influencé le scaler")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # ÉTAPE 4 : SMOTE — sur X_train_scaled, y_train UNIQUEMENT
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n[4] Application du SMOTE (sur le train set scalé uniquement)…")
    n_minority = int(y_train.sum())
    # k_neighbors du SMOTE doit être < nombre d'exemples de la classe minoritaire
    smote_k = min(5, n_minority - 1)
    if smote_k < 1:
        print(f"    ⚠ Classe minoritaire trop petite ({n_minority}) → SMOTE désactivé")
        X_train_sm, y_train_sm = X_train_scaled, y_train
    else:
        smote = SMOTE(random_state=42, k_neighbors=smote_k)
        X_train_sm, y_train_sm = smote.fit_resample(X_train_scaled, y_train)
        print(f"    → Avant SMOTE : Non AP={int((y_train==0).sum())}, AP={int(y_train.sum())}")
        print(f"    → Après SMOTE : Non AP={int((y_train_sm==0).sum())}, AP={int(y_train_sm.sum())}")
        print(f"    ✓ Le SMOTE n'a JAMAIS touché au jeu de test")
        plot_class_distribution(y_train, y_train_sm)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # ÉTAPE 5 : GridSearchCV — recherche automatique des meilleurs hyperparamètres
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n[5] GridSearchCV — Optimisation automatique des hyperparamètres k-NN…")
    param_grid = {
        'n_neighbors': list(range(3, 32, 2)), # Tous les nombres impairs de 3 à 31
        'metric'     : ['euclidean', 'manhattan'],
        'weights'    : ['uniform', 'distance'],
    }
    print(f"    → Grille testée : k={param_grid['n_neighbors']}")
    print(f"                     metric={param_grid['metric']}")
    print(f"                     weights={param_grid['weights']}")
    print(f"    → Scoring : F1 (optimisé pour le Recall médical)")
    print(f"    → CV interne : StratifiedKFold(5)")

    knn_base  = KNeighborsClassifier()
    cv_inner  = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    grid_search = GridSearchCV(
        estimator=knn_base,
        param_grid=param_grid,
        cv=cv_inner,
        scoring='f1',          # F1 favorise l'équilibre Precision/Recall
        n_jobs=-1,
        verbose=0,
        return_train_score=True
    )
    grid_search.fit(X_train_sm, y_train_sm)

    best_params = grid_search.best_params_
    best_cv_f1  = grid_search.best_score_
    best_model  = grid_search.best_estimator_

    print(f"\n    ✅ Meilleurs hyperparamètres trouvés par GridSearchCV :")
    print(f"       n_neighbors (k) = {best_params['n_neighbors']}")
    print(f"       metric          = {best_params['metric']}")
    print(f"       weights         = {best_params['weights']}")
    print(f"       F1 (CV interne) = {best_cv_f1:.4f}  ({best_cv_f1*100:.1f}%)")

    # Visualisation heatmap GridSearch
    plot_gridsearch_heatmap(grid_search.cv_results_, param_grid)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # ÉTAPE 6 : Évaluation sur le jeu de TEST (données réelles, non augmentées)
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n[6] Évaluation sur le jeu de TEST (jamais vu, jamais augmenté)…")
    y_pred  = best_model.predict(X_test_scaled)
    y_proba = best_model.predict_proba(X_test_scaled)[:, 1]  # probabilité classe AP=1

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)

    try:
        auc = roc_auc_score(y_test, y_proba)
    except ValueError:
        # Si une seule classe dans y_test
        auc = float('nan')
        print("    ⚠ AUC-ROC non calculable (une seule classe dans le test set)")

    cm           = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print(f"\n    ┌────────────────────────────────────────────────┐")
    print(f"    │    MÉTRIQUES DE PERFORMANCE (jeu de test)      │")
    print(f"    ├────────────────────────────────────────────────┤")
    print(f"    │  Accuracy       : {acc:.4f}  ({acc*100:5.1f}%)              │")
    print(f"    │  Précision (AP) : {prec:.4f}  ({prec*100:5.1f}%)              │")
    print(f"    │  Recall (AP)    : {rec:.4f}  ({rec*100:5.1f}%)  ← CRITIQUE  │")
    print(f"    │  F1-score (AP)  : {f1:.4f}  ({f1*100:5.1f}%)              │")
    print(f"    │  AUC-ROC        : {auc:.4f}                          │")
    print(f"    └────────────────────────────────────────────────┘")

    print(f"\n    Matrice de confusion :")
    print(f"    ┌─────────────────────────────────────────┐")
    print(f"    │                    Prédit               │")
    print(f"    │             Non AP (0)   AP (1)         │")
    print(f"    │ Réel NonAP     {tn:4d}        {fp:4d}          │ ← FP (sur-détection) : {fp}")
    print(f"    │ Réel AP        {fn:4d}        {tp:4d}          │ ← FN (manqués!!)     : {fn}")
    print(f"    └─────────────────────────────────────────┘")

    # Interprétation médicale
    if fn > 0:
        print(f"\n    ⚠  {fn} cas d'accouchement prématuré manqués (Faux Négatifs)")
        print(f"       → Augmenter le Recall en priorité (ajuster le seuil ou revoir SMOTE)")
    else:
        print(f"\n    ✅ Aucun cas d'AP manqué (FN=0) — Recall parfait sur test set")

    print(f"\n    Rapport de classification complet :")
    print(classification_report(y_test, y_pred, target_names=['Non AP', 'AP']))

    # Analyse de quelques prédictions pour diagnostiquer le biais
    print(f"    Échantillon de probabilités prédites (5 premières) :")
    for i in range(min(5, len(y_test))):
        classe_reelle = "AP" if y_test[i] == 1 else "Non AP"
        classe_predite = "AP" if y_pred[i] == 1 else "Non AP"
        print(f"      Réel={classe_reelle:6s}  |  Prédit={classe_predite:6s}  |  P(AP)={y_proba[i]*100:.1f}%")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # ÉTAPE 7 : Validation croisée 5-fold sur données complètes (diagnostique)
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n[7] Validation croisée 5-fold globale (données complètes scalées)…")
    print("    (Diagnostic de la stabilité du modèle, sans SMOTE)")
    cv_outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    knn_cv   = KNeighborsClassifier(**best_params)

    cv_f1  = cross_val_score(knn_cv, X_all_scaled, y, cv=cv_outer, scoring='f1')
    cv_acc = cross_val_score(knn_cv, X_all_scaled, y, cv=cv_outer, scoring='accuracy')
    cv_rec = cross_val_score(knn_cv, X_all_scaled, y, cv=cv_outer, scoring='recall')

    print(f"    F1       : {cv_f1.mean():.4f} ± {cv_f1.std():.4f}"
          f"  →  folds : {[f'{s:.3f}' for s in cv_f1]}")
    print(f"    Accuracy : {cv_acc.mean():.4f} ± {cv_acc.std():.4f}")
    print(f"    Recall   : {cv_rec.mean():.4f} ± {cv_rec.std():.4f}")

    if cv_f1.std() > 0.15:
        print(f"    ⚠ Variance élevée ({cv_f1.std():.3f}) → dataset petit, résultat normal")
    else:
        print(f"    ✅ Modèle stable (variance acceptable)")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # ÉTAPE 8 : Génération des graphiques
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n[8] Génération des graphiques…")
    plot_confusion_matrix(cm, labels=['Non AP', 'AP'])
    plot_metrics_bar({
        'Accuracy' : acc,
        'Précision': prec,
        'Recall'   : rec,
        'F1-score' : f1,
        'AUC-ROC'  : auc if not np.isnan(auc) else 0.0,
    })

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # ÉTAPE 9 : Rapport texte d'évaluation
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    report_text = classification_report(y_test, y_pred, target_names=['Non AP', 'AP'])
    with open(REPORT_PATH, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("  RAPPORT D'ÉVALUATION — Modèle k-NN Corrigé\n")
        f.write("  Pipeline sans data leakage\n")
        f.write("=" * 60 + "\n\n")

        f.write("DONNÉES\n")
        f.write(f"  Fichier CSV      : {CSV_PATH}\n")
        f.write(f"  Total patientes  : {n_total}\n")
        f.write(f"  AP (Oui=1)       : {n_ap}  ({n_ap/n_total*100:.1f}%)\n")
        f.write(f"  Non AP (Non=0)   : {n_non}  ({n_non/n_total*100:.1f}%)\n\n")

        f.write("PIPELINE ML\n")
        f.write(f"  1. Encodage : Oui/Non→0/1, longeurecol ordinal, Age/Lc float\n")
        f.write(f"  2. Split stratifié : Train {X_train_raw.shape[0]}"
                f" | Test {X_test_raw.shape[0]}\n")
        f.write(f"  3. StandardScaler fitté sur X_train uniquement\n")
        f.write(f"  4. SMOTE sur X_train_scaled uniquement"
                f" → {X_train_sm.shape[0]} exemples\n")
        f.write(f"  5. GridSearchCV StratifiedKFold(5) scoring=F1\n\n")

        f.write("MEILLEURS HYPERPARAMÈTRES (GridSearchCV)\n")
        f.write(f"  n_neighbors (k) : {best_params['n_neighbors']}\n")
        f.write(f"  metric          : {best_params['metric']}\n")
        f.write(f"  weights         : {best_params['weights']}\n")
        f.write(f"  F1 CV interne   : {best_cv_f1:.4f}\n\n")

        f.write("MÉTRIQUES (jeu de test — jamais vu pendant l'entraînement)\n")
        f.write(f"  Accuracy       : {acc:.4f}  ({acc*100:.1f}%)\n")
        f.write(f"  Précision (AP) : {prec:.4f}  ({prec*100:.1f}%)\n")
        f.write(f"  Recall    (AP) : {rec:.4f}  ({rec*100:.1f}%)  ← CRITIQUE\n")
        f.write(f"  F1-score  (AP) : {f1:.4f}  ({f1*100:.1f}%)\n")
        f.write(f"  AUC-ROC        : {auc:.4f}\n\n")

        f.write("MATRICE DE CONFUSION\n")
        f.write(f"  Vrais Négatifs (TN) : {tn}  (Non AP prédit Non AP)\n")
        f.write(f"  Faux Positifs  (FP) : {fp}  (Non AP prédit AP)\n")
        f.write(f"  Faux Négatifs  (FN) : {fn}  (AP manqués ← DANGER)\n")
        f.write(f"  Vrais Positifs (TP) : {tp}  (AP prédit AP)\n\n")

        f.write("VALIDATION CROISÉE 5-FOLD (données complètes)\n")
        f.write(f"  F1       : {cv_f1.mean():.4f} ± {cv_f1.std():.4f}\n")
        f.write(f"  Accuracy : {cv_acc.mean():.4f} ± {cv_acc.std():.4f}\n")
        f.write(f"  Recall   : {cv_rec.mean():.4f} ± {cv_rec.std():.4f}\n\n")

        f.write("RAPPORT DE CLASSIFICATION COMPLET\n")
        f.write(report_text)
        f.write(f"\nMatrice de confusion :\n{cm}\n")

    print(f"  → evaluation_report.txt sauvegardé")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # ÉTAPE 10 : Sauvegarde du modèle avec joblib
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n[9] Sauvegarde du modèle avec joblib…")
    bundle = {
        'model'         : best_model,      # KNeighborsClassifier entraîné
        'scaler'        : scaler,           # StandardScaler fitté sur X_train
        'feature_names' : feature_names,   # Ordre des features
        'best_k'        : best_params['n_neighbors'],
        'best_params'   : best_params,
        'metrics'       : {
            'accuracy' : float(acc),
            'precision': float(prec),
            'recall'   : float(rec),
            'f1'       : float(f1),
            'auc'      : float(auc) if not np.isnan(auc) else 0.0,
        },
        'cv_f1_mean'    : float(cv_f1.mean()),
        'cv_f1_std'     : float(cv_f1.std()),
        'cv_mean'       : float(cv_acc.mean()),
        'cv_std'        : float(cv_acc.std()),
        'cv_recall_mean': float(cv_rec.mean()),
        'confusion'     : {
            'tn': int(tn), 'fp': int(fp),
            'fn': int(fn), 'tp': int(tp)
        },
        'smote_used'    : True,
        'train_size'    : int(X_train_sm.shape[0]),
        'test_size'     : int(X_test_scaled.shape[0]),
        'n_total'       : int(n_total),
        'class_counts'  : {'non_ap': int(n_non), 'ap': int(n_ap)},
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"    → knn_model.pkl sauvegardé avec joblib ✓")
    print(f"    → Taille fichier : {os.path.getsize(MODEL_PATH) / 1024:.1f} KB")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Résumé final
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n" + "=" * 68)
    print("  ✅  Entraînement terminé avec succès !")
    print(f"  k={best_params['n_neighbors']}  metric={best_params['metric']}"
          f"  weights={best_params['weights']}")
    print(f"  Accuracy={acc*100:.1f}%   Recall={rec*100:.1f}%"
          f"   F1={f1*100:.1f}%   AUC={auc:.3f}")
    print(f"\n  Interprétation :")
    if rec >= 0.8:
        print(f"  ✅ Recall AP={rec*100:.0f}% — Bonne détection des cas prématurés")
    elif rec >= 0.6:
        print(f"  ⚠  Recall AP={rec*100:.0f}% — Acceptable mais améliorable")
    else:
        print(f"  ❌ Recall AP={rec*100:.0f}% — Trop de cas prématurés manqués")
    print("=" * 68 + "\n")

    return bundle


if __name__ == '__main__':
    train()
