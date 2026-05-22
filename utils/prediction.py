"""
utils/prediction.py
===================
Module de prédiction utilisant le modèle k-NN sauvegardé avec joblib.

Compatible avec le pipeline corrigé (sans multiplicateurs de risque).
Combine la probabilité KNN avec un score clinique pour un résultat plus fiable.
"""

import numpy as np
import joblib
import os
from utils.preprocessing import (
    preprocess_single_patient,
    clinical_risk_assessment,
    compute_final_risk,
)

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'model', 'knn_model.pkl')


def load_model():
    """
    Charge le bundle complet depuis knn_model.pkl (joblib).

    Retourne
    --------
    model : KNeighborsClassifier entraîné
    scaler : StandardScaler fitté sur X_train
    feature_names : liste des features dans l'ordre d'entraînement
    """
    bundle = joblib.load(MODEL_PATH)
    return bundle['model'], bundle['scaler'], bundle['feature_names']


def predict_patient(patient_dict: dict) -> dict:
    """
    Prédit le risque d'accouchement prématuré pour une nouvelle patiente.

    Combine deux sources d'information :
      1. KNN (data-driven) : probabilité basée sur les k voisins les plus proches
      2. Score clinique (knowledge-driven) : évaluation médicale des facteurs de risque

    La probabilité finale est : 70% KNN + 30% clinique.

    Parameters
    ----------
    patient_dict : dict
        Dictionnaire avec les valeurs encodées :
          - Colonnes binaires : 0 ou 1 (int)
          - longeurecol       : 0 (<25mm) ou 1 (>25mm)
          - Age               : float
          - Lc                : float

    Returns
    -------
    dict avec :
        prediction      : 'AP' ou 'Non AP'
        probabilite     : float (0-100) — risque FINAL combiné
        risque_knn      : float (0-100) — probabilité brute KNN
        risque_clinique : dict  — détail du score clinique
        risque_label    : str   — 'Élevé', 'Modéré', 'Faible'
        voisins_ap      : int   — nombre de voisins k-NN classifiés AP
        voisins_non_ap  : int   — nombre de voisins k-NN classifiés Non AP
        k               : int   — nombre de voisins utilisé
        classe          : int   — 1=AP, 0=Non AP
    """
    model, scaler, feature_names = load_model()

    # Prétraitement : encodage + scaling du vecteur patient (SANS poids artificiels)
    X_new = preprocess_single_patient(patient_dict, scaler)

    # Prédiction de classe par KNN
    classe = int(model.predict(X_new)[0])

    # Probabilités KNN via predict_proba
    probas = model.predict_proba(X_new)[0]   # [prob_NonAP, prob_AP]
    classes_list = list(model.classes_)
    ap_idx = classes_list.index(1) if 1 in classes_list else -1
    prob_knn = float(probas[ap_idx]) * 100 if ap_idx >= 0 else 0.0

    # Voisins les plus proches
    k = model.n_neighbors
    distances, indices = model.kneighbors(X_new)
    y_train = model._y  # labels d'entraînement stockés dans le modèle sklearn
    neighbor_labels  = [int(y_train[i]) for i in indices[0]]
    voisins_ap       = sum(1 for lbl in neighbor_labels if lbl == 1)
    voisins_non_ap   = sum(1 for lbl in neighbor_labels if lbl == 0)

    # Risque final combiné (KNN 70% + Clinique 30%)
    risk_result = compute_final_risk(prob_knn, patient_dict)

    # La classe finale est déterminée par le risque combiné (seuil 50%)
    classe_finale = 1 if risk_result['risque_final'] >= 50 else 0

    return {
        'prediction'      : 'AP' if classe_finale == 1 else 'Non AP',
        'probabilite'     : risk_result['risque_final'],
        'risque_knn'      : risk_result['risque_knn'],
        'risque_clinique' : risk_result['risque_clinique'],
        'risque_label'    : risk_result['risque_label'],
        'voisins_ap'      : voisins_ap,
        'voisins_non_ap'  : voisins_non_ap,
        'k'               : k,
        'classe'          : classe_finale,
    }
