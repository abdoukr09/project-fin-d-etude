#!/usr/bin/env python
"""
run.py — Script de lancement principal de l'application PrémaIA
=====================================================================
Système intelligent de prédiction du risque d'accouchement prématuré
Algorithme : k-Nearest Neighbors (k-NN)
=====================================================================
Usage : python run.py
"""

import os
import sys
import subprocess

# Répertoire racine du projet
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

MODEL_PATH = os.path.join(BASE_DIR, 'model', 'knn_model.pkl')

# Détection automatique du CSV (Bd_Pfe.csv en priorité, sinon data/dataset.csv)
_CSV_CANDIDATES = [
    os.path.join(BASE_DIR, 'Bd_Pfe.csv'),
    os.path.join(BASE_DIR, 'data', 'dataset.csv'),
]
DATA_PATH = next((p for p in _CSV_CANDIDATES if os.path.exists(p)), None)

print("=" * 62)
print("   PrémaIA — Prédiction Accouchement Prématuré (k-NN)")
print("=" * 62)

# Vérification des données
if DATA_PATH is None:
    print("\n[ERREUR] Aucun fichier de données trouvé.")
    print("   Cherché dans :")
    for p in _CSV_CANDIDATES:
        print(f"     {p}")
    sys.exit(1)
else:
    print(f"\n[OK] Données trouvées : {DATA_PATH}")

# Vérification / entraînement du modèle
if not os.path.exists(MODEL_PATH):
    print("\n[INFO] Le modèle k-NN n'a pas encore été entraîné.")
    print("       Lancement de l'entraînement automatique...\n")
    result = subprocess.run(
        [sys.executable, os.path.join(BASE_DIR, 'model', 'train_model.py')],
        cwd=BASE_DIR
    )
    if result.returncode != 0:
        print("\n[ERREUR] L'entraînement du modèle a échoué.")
        sys.exit(1)
    print("\n[OK] Modèle entraîné et sauvegardé avec succès !")
else:
    # Charger et afficher les métriques du modèle existant avec joblib
    try:
        import joblib
        bundle = joblib.load(MODEL_PATH)
        m  = bundle.get('metrics', {})
        k  = bundle.get('best_k', '?')
        bp = bundle.get('best_params', {})
        print(f"\n[OK] Modèle k-NN chargé")
        print(f"     k={k}  metric={bp.get('metric','?')}  weights={bp.get('weights','?')}")
        print(f"     Accuracy  : {m.get('accuracy', 0)*100:.1f}%")
        print(f"     Recall AP : {m.get('recall',   0)*100:.1f}%  <- detecte les cas prematures")
        print(f"     F1-score  : {m.get('f1',       0)*100:.1f}%")
        print(f"     AUC-ROC   : {m.get('auc',      0):.3f}")
    except Exception as e:
        print(f"[OK] Modèle trouvé. (détail : {e})")

# Lancement de Flask
print("\n" + "=" * 62)
print("   Lancement du serveur Flask...")
print("=" * 62)
print("\n   Ouvrez votre navigateur sur :")
print("       http://127.0.0.1:5000")
print("\n   Appuyez sur CTRL+C pour arrêter le serveur.")
print("=" * 62 + "\n")

# Lancer app.py depuis la racine du projet
app_file = os.path.join(BASE_DIR, 'app', 'app.py')
os.chdir(BASE_DIR)
os.execv(sys.executable, [sys.executable, app_file])
