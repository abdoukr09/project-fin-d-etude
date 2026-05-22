"""
check_model.py
==============
Vérification complète du modèle k-NN sauvegardé.
Exécuter : python check_model.py (depuis la racine du projet)
"""

import os
import joblib
import numpy as np

MODEL_PATH = os.path.join('model', 'knn_model.pkl')

# Chargement
if not os.path.exists(MODEL_PATH):
    print(f"[ERREUR] Fichier introuvable : {MODEL_PATH}")
    print("Lancez d'abord : python model/train_model.py")
    exit(1)

b = joblib.load(MODEL_PATH)

# Affichage des résultats
sep = "=" * 54

print(sep)
print("  RESULTATS DU MODELE k-NN CORRIGE")
print("  Pipeline sans data leakage")
print(sep)

print("\n--- Donnees ---")
d = b.get('class_counts', {})
n_total = b.get('n_total', '?')
print(f"  Total patientes  : {n_total}")
print(f"  AP  (Oui = 1)    : {d.get('ap', '?')}")
print(f"  Non AP (Non = 0) : {d.get('non_ap', '?')}")
print(f"  Train (post-SMOTE): {b.get('train_size', '?')}")
print(f"  Test (original)  : {b.get('test_size', '?')}")

print("\n--- Meilleurs hyperparametres (GridSearchCV) ---")
p = b['best_params']
print(f"  k (n_neighbors)  : {p['n_neighbors']}")
print(f"  metric           : {p['metric']}")
print(f"  weights          : {p['weights']}")
print(f"  F1 CV interne    : {b.get('cv_f1_mean', 0)*100:.2f}%")

print("\n--- Metriques (jeu de TEST - jamais vu) ---")
m = b['metrics']
print(f"  Accuracy         : {m['accuracy']*100:.2f}%")
print(f"  Precision (AP)   : {m['precision']*100:.2f}%")
print(f"  Recall (AP)      : {m['recall']*100:.2f}%  <-- CRITIQUE")
print(f"  F1-score (AP)    : {m['f1']*100:.2f}%")
print(f"  AUC-ROC          : {m['auc']:.4f}")

print("\n--- Matrice de confusion ---")
c = b['confusion']
print(f"  Vrais Negatifs (TN) : {c['tn']}  (Non AP -> Non AP)")
print(f"  Faux Positifs  (FP) : {c['fp']}  (Non AP -> AP)  over-detection")
print(f"  Faux Negatifs  (FN) : {c['fn']}  (AP -> Non AP)  DANGER!")
print(f"  Vrais Positifs (TP) : {c['tp']}  (AP -> AP)")

print("\n--- Cross-Validation 5-fold (donnees completes) ---")
print(f"  F1 moyen         : {b.get('cv_f1_mean', 0)*100:.2f}% +/- {b.get('cv_f1_std', 0)*100:.2f}%")
print(f"  Accuracy moyenne : {b.get('cv_mean', 0)*100:.2f}% +/- {b.get('cv_std', 0)*100:.2f}%")
print(f"  Recall moyen     : {b.get('cv_recall_mean', 0)*100:.2f}%")

print("\n--- Test de prediction sur une patiente exemple ---")
from utils.preprocessing import preprocess_single_patient, compute_final_risk, FEATURE_ORDER

scaler = b['scaler']
model  = b['model']

def test_patient(label, patient_dict):
    """Teste une patiente et affiche les résultats combinés KNN + Clinique."""
    X = preprocess_single_patient(patient_dict, scaler)
    probas = model.predict_proba(X)[0]
    classes_list = list(model.classes_)
    ap_idx = classes_list.index(1) if 1 in classes_list else -1
    prob_knn = float(probas[ap_idx]) * 100 if ap_idx >= 0 else 0.0
    
    risk = compute_final_risk(prob_knn, patient_dict)
    classe = 1 if risk['risque_final'] >= 50 else 0
    
    print(f"\n  {label}:")
    print(f"  -> KNN brut    : {risk['risque_knn']:.1f}%")
    print(f"  -> Clinique    : {risk['risque_clinique']['percentage']:.1f}% ({risk['risque_clinique']['n_factors']} facteurs)")
    print(f"  -> Risque final: {risk['risque_final']:.1f}% ({risk['risque_label']})")
    print(f"  -> Prediction  : {'AP (Accouchement Premature)' if classe == 1 else 'Non AP'}")
    if risk['risque_clinique']['factors']:
        print(f"  -> Facteurs    : {', '.join(f[0] for f in risk['risque_clinique']['factors'])}")

# Patiente 1 : col court, age < 20, ANCDAP (risque élevé)
test_patient("Patiente a risque (age=19, col court, ANCDAP)", {
    'Annemie': 0, 'IGU': 0, 'Diabete': 0, 'longeurecol': 0,
    'AgeMoins20ans': 1, 'AgePlus35ans': 0, 'Age': 19, 'Lc': 15,
    'IMCinsuffisant': 0, 'IMCnormal': 1, 'IMCobesite': 0,
    'Cerclage': 0, 'ANCDAPABRT': 0, 'ANCDAP': 1, 'G1': 0, 'G5': 0, 'GG': 0
})

# Patiente 2 : aucun facteur de risque
test_patient("Patiente saine (age=30, col normal, aucun risque)", {
    'Annemie': 0, 'IGU': 0, 'Diabete': 0, 'longeurecol': 1,
    'AgeMoins20ans': 0, 'AgePlus35ans': 0, 'Age': 30, 'Lc': 35,
    'IMCinsuffisant': 0, 'IMCnormal': 1, 'IMCobesite': 0,
    'Cerclage': 0, 'ANCDAPABRT': 0, 'ANCDAP': 0, 'G1': 0, 'G5': 0, 'GG': 0
})

# Patiente 3 : col court SANS GG (le cas du bug original)
test_patient("Patiente col court SANS GG (cas du bug)", {
    'Annemie': 0, 'IGU': 0, 'Diabete': 0, 'longeurecol': 0,
    'AgeMoins20ans': 0, 'AgePlus35ans': 0, 'Age': 28, 'Lc': 20,
    'IMCinsuffisant': 0, 'IMCnormal': 1, 'IMCobesite': 0,
    'Cerclage': 0, 'ANCDAPABRT': 0, 'ANCDAP': 0, 'G1': 1, 'G5': 0, 'GG': 0
})

# Patiente 4 : grossesse gémellaire (GG=Oui)
test_patient("Patiente avec GG (jumeaux, age=35, col court)", {
    'Annemie': 0, 'IGU': 0, 'Diabete': 0, 'longeurecol': 0,
    'AgeMoins20ans': 0, 'AgePlus35ans': 0, 'Age': 35, 'Lc': 15,
    'IMCinsuffisant': 0, 'IMCnormal': 1, 'IMCobesite': 0,
    'Cerclage': 0, 'ANCDAPABRT': 0, 'ANCDAP': 0, 'G1': 0, 'G5': 0, 'GG': 1
})

print("\n--- Fichiers generes ---")
files = [
    'model/knn_model.pkl',
    'model/evaluation_report.txt',
    'model/confusion_matrix.png',
    'model/metrics_bar.png',
    'model/k_selection.png',
    'model/k_selection_euclidean.png',
    'model/k_selection_manhattan.png',
    'model/class_distribution.png',
]
for fp in files:
    if os.path.exists(fp):
        size_kb = os.path.getsize(fp) // 1024
        print(f"  OK       {fp}  ({size_kb} KB)")
    else:
        print(f"  MANQUANT {fp}")

print()
print(sep)
print("  Verification terminee.")
print(sep)
