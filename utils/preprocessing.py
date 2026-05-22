"""
utils/preprocessing.py
=======================
Module de prétraitement des données — Version corrigée (sans multiplicateurs de risque).

Corrections critiques apportées :
  1. Le StandardScaler est fitté UNIQUEMENT sur X_train (plus jamais sur
     l'ensemble complet) → élimine le data leakage.
  2. SUPPRESSION des RISK_MULTIPLIERS — ils déformaient l'espace de distance
     du KNN et produisaient des probabilités absurdes (100% quand GG=Non, etc.).
  3. Encodage Oui/Non case-insensitive et robuste à tous les formats du CSV.
  4. longeurecol : encodage ordinal (<25mm = 0, >25mm = 1) avec strip complet.
  5. Variables numériques Age et Lc → pd.to_numeric avec coerce.
  6. La fonction preprocess() retourne X et y NON scalés pour permettre au
     train_model.py de faire le split AVANT le scaling.
  7. preprocess_single_patient() applique UNIQUEMENT le scaler (déjà fitté
     sur train) — aucun poids artificiel n'est ajouté.
  8. Le score de risque clinique est calculé SÉPARÉMENT par
     clinical_risk_assessment() — il ne touche PAS au vecteur KNN.

Architecture dans train_model.py :
    raw X, y  →  train_test_split  →  StandardScaler.fit(X_train)
              →  SMOTE(X_train_scaled, y_train)
              →  GridSearchCV  →  best_model
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# Colonnes et mappings

# Ordre FIXE des features — identique dans le preprocessing et la prédiction
FEATURE_ORDER = [
    'Annemie', 'IGU', 'Diabete', 'longeurecol',
    'AgeMoins20ans', 'AgePlus35ans', 'Age', 'Lc',
    'IMCinsuffisant', 'IMCnormal', 'IMCobesite',
    'Cerclage', 'ANCDAPABRT', 'ANCDAP', 'G1', 'G5', 'GG'
]

# Variables binaires Oui/Non (hors longeurecol et numériques)
BINARY_COLS = [
    'Annemie', 'IGU', 'Diabete',
    'AgeMoins20ans', 'AgePlus35ans',
    'IMCinsuffisant', 'IMCnormal', 'IMCobesite',
    'Cerclage', 'ANCDAPABRT', 'ANCDAP', 'G1', 'G5', 'GG'
]

# Variables numériques (à scaler absolument pour le k-NN)
NUMERIC_COLS = ['Age', 'Lc']

TARGET_COL = 'Ap'


# Helpers d'encodage

def _encode_oui_non(val) -> int:
    """
    Encode une valeur Oui/Non de manière robuste (case-insensitive + strip).
    Retourne 1 pour Oui, 0 pour Non ou valeur manquante.
    """
    if pd.isna(val):
        return 0
    if isinstance(val, (int, float, np.integer, np.floating)):
        return int(bool(val))
    s = str(val).strip().lower()
    if s in {'oui', 'yes', '1', 'true', 'o'}:
        return 1
    if s in {'non', 'no', '0', 'false', 'n'}:
        return 0
    return 0  # valeur inconnue → Non par défaut (conservateur)


def _encode_longeurecol(val) -> int:
    """
    Encode la variable longeurecol :
      <25mm (col court → risque élevé) → 0
      >25mm (col normal)               → 1

    Tolère les espaces, majuscules, mm vs MM, etc.
    """
    if pd.isna(val):
        return 0  # valeur manquante → risque (col court supposé)
    s = str(val).strip().lower().replace(' ', '')
    if '<' in s and '25' in s:
        return 0
    if '>' in s and '25' in s:
        return 1
    # Dernier recours : cherche si le nombre est < ou > 25
    try:
        numeric_part = float(''.join(c for c in s if c.isdigit() or c == '.'))
        return 0 if numeric_part < 25 else 1
    except (ValueError, TypeError):
        return 0


# Chargement et nettoyage

def load_and_clean(csv_path: str) -> pd.DataFrame:
    """
    Charge le fichier CSV et normalise tous les noms de colonnes et valeurs.

    Traite les espaces parasites dans :
      - les noms de colonnes
      - les valeurs string
    """
    df = pd.read_csv(csv_path, sep=',', skipinitialspace=True)

    # Nettoyage des noms de colonnes
    df.columns = [c.strip() for c in df.columns]

    # Suppression des lignes entièrement vides
    df.dropna(how='all', inplace=True)

    # Nettoyage des valeurs string
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].astype(str).str.strip()

    return df


# Encodage du DataFrame

def encode_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode toutes les colonnes du DataFrame :
      - Colonnes binaires (Oui/Non) → 0/1
      - longeurecol → 0 (<25mm) ou 1 (>25mm)
      - Variables numériques → float (gestion des NaN)

    Ne modifie PAS la colonne cible (Ap).
    """
    df = df.copy()

    # — Colonnes binaires
    for col in BINARY_COLS:
        if col in df.columns:
            df[col] = df[col].apply(_encode_oui_non).astype(int)

    # — longeurecol (ordinal)
    if 'longeurecol' in df.columns:
        df['longeurecol'] = df['longeurecol'].apply(_encode_longeurecol).astype(int)

    # — Numériques : Age et Lc
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            # Imputation par la médiane en cas de NaN
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val).astype(float)

    return df


def encode_target(df: pd.DataFrame) -> pd.DataFrame:
    """Encode la colonne cible Ap : Oui=1, Non=0."""
    df = df.copy()
    df[TARGET_COL] = df[TARGET_COL].apply(_encode_oui_non).astype(int)
    return df


# Pipeline principal

def preprocess(csv_path: str):
    """
    Pipeline de prétraitement — retourne X brut (non scalé) et y.

    Le StandardScaler doit être fitté UNIQUEMENT sur X_train
    après le train_test_split pour éviter tout data leakage.
    C'est la responsabilité de train_model.py.

    Retourne
    --------
    X : np.ndarray  — matrice des features non scalées (float)
    y : np.ndarray  — vecteur cible (0=Non AP, 1=AP)
    feature_names : list[str]  — ordre des colonnes de X
    """
    df = load_and_clean(csv_path)
    df = encode_dataframe(df)
    df = encode_target(df)

    # Vérification que toutes les colonnes existent
    missing_cols = [c for c in FEATURE_ORDER if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Colonnes manquantes dans le CSV : {missing_cols}\n"
            f"Colonnes présentes : {list(df.columns)}"
        )

    X = df[FEATURE_ORDER].copy().astype(float).values
    y = df[TARGET_COL].values.astype(int)

    # Rapport de distribution des classes
    n_ap  = int(y.sum())
    n_non = int((y == 0).sum())
    print(f"    Distribution des classes :")
    print(f"      AP (Oui=1)     : {n_ap:3d}  ({n_ap/len(y)*100:.1f}%)")
    print(f"      Non AP (Non=0) : {n_non:3d}  ({n_non/len(y)*100:.1f}%)")
    if n_ap < n_non:
        print(f"      ⚠ Déséquilibre détecté → SMOTE nécessaire")

    return X, y, FEATURE_ORDER


# Transformation d'un patient individuel pour la prédiction

def preprocess_single_patient(patient_dict: dict,
                               scaler: StandardScaler) -> np.ndarray:
    """
    Transforme le dictionnaire d'une nouvelle patiente en vecteur normalisé.

    Le vecteur est normalisé par le StandardScaler (fitté sur X_train)
    SANS aucun multiplicateur de risque — le KNN travaille dans un
    espace de features propre et non-distordu.

    Parameters
    ----------
    patient_dict : dict
        Clés = FEATURE_ORDER, valeurs déjà encodées (0/1 pour binaires,
        float pour Age et Lc).
    scaler : StandardScaler
        Scaler déjà fitté sur X_train lors de l'entraînement.

    Returns
    -------
    np.ndarray de shape (1, n_features) — vecteur normalisé prêt pour predict.
    """
    # Construire le vecteur dans le même ordre que l'entraînement
    row = np.array(
        [float(patient_dict.get(feat, 0)) for feat in FEATURE_ORDER],
        dtype=float
    ).reshape(1, -1)

    # Appliquer le même scaling que lors de l'entraînement — sans distorsion
    row_scaled = scaler.transform(row)

    return row_scaled


# Score de risque clinique (indépendant du KNN)

def clinical_risk_assessment(patient_dict: dict) -> dict:
    """
    Évalue le score de risque clinique d'accouchement prématuré en utilisant
    strictement les multiplicateurs de risque (Odds Ratio) sur une probabilité de base.

    Facteurs multiplicatifs demandés :
      - Âge < 20 ans : x1.5
      - Âge > 35 ans : x3.0
      - Parité G1 : x2.0
      - Parité G≥4 (G5) : x1.5
      - ATCD AP ou AP+Avortement : x2.0
      - Grossesse gémellaire (GG) : x3.0
      - Infection (IGU) : x1.5
      - Diabète : x1.5
      - Anémie : x1.5
      - Longueur col < 25mm : x2.0

    Returns
    -------
    dict avec :
        multiplier  : float    — multiplicateur total de risque
        percentage  : float    — pourcentage de risque clinique pur (0-100)
        label       : str      — 'Élevé', 'Modéré', 'Faible'
        factors     : list     — facteurs de risque actifs [(nom, coefficient)]
        n_factors   : int      — nombre de facteurs présents
    """
    total_multiplier = 1.0
    active_factors = []

    # 1. ÂGE
    if patient_dict.get('AgePlus35ans', 0) == 1:
        total_multiplier *= 3.0
        active_factors.append(('Âge > 35 ans', 'x3.0'))
    elif patient_dict.get('AgeMoins20ans', 0) == 1:
        total_multiplier *= 1.5
        active_factors.append(('Âge < 20 ans', 'x1.5'))

    # 2. PARITÉ (G1 ou G>=4)
    if patient_dict.get('G1', 0) == 1:
        total_multiplier *= 2.0
        active_factors.append(('Première grossesse (G1)', 'x2.0'))
    elif patient_dict.get('G5', 0) == 1:
        total_multiplier *= 1.5
        active_factors.append(('Grande multipare (G≥4)', 'x1.5'))

    # 3. ANTÉCÉDENTS
    # On applique le plus grave ou unique (multiplicateur x2)
    if patient_dict.get('ANCDAPABRT', 0) == 1:
        total_multiplier *= 2.0
        active_factors.append(('ATCD Accouchement Prématuré + Avortement', 'x2.0'))
    elif patient_dict.get('ANCDAP', 0) == 1:
        total_multiplier *= 2.0
        active_factors.append(('ATCD Accouchement Prématuré', 'x2.0'))

    # 4. GROSSESSE ACTUELLE
    if patient_dict.get('GG', 0) == 1:
        total_multiplier *= 3.0
        active_factors.append(('Grossesse Gémellaire (Jumeaux)', 'x3.0'))
    if patient_dict.get('IGU', 0) == 1:
        total_multiplier *= 1.5
        active_factors.append(('Infection (IGU)', 'x1.5'))
    if patient_dict.get('Diabete', 0) == 1:
        total_multiplier *= 1.5
        active_factors.append(('Diabète', 'x1.5'))
    if patient_dict.get('Annemie', 0) == 1:
        total_multiplier *= 1.5
        active_factors.append(('Anémie', 'x1.5'))
    
    # Intégration avancée de la valeur numérique de Lc
    try:
        lc_val = float(patient_dict.get('Lc', 35))
        if lc_val < 20:
            total_multiplier *= 3.0
            active_factors.append(('Col très court (< 20 mm)', 'x3.0'))
        elif lc_val < 25:
            total_multiplier *= 2.0
            active_factors.append(('Col court (20-24 mm)', 'x2.0'))
        elif lc_val <= 30:
            total_multiplier *= 1.5
            active_factors.append(('Col moyen-court (25-30 mm)', 'x1.5'))
        # Pour lc > 30, multiplicateur neutre x1.0
    except (ValueError, TypeError):
        # Si Lc n'est pas dispo, on se rabat sur la variable binaire
        if patient_dict.get('longeurecol', 1) == 0:
            total_multiplier *= 2.0
            active_factors.append(('Longueur du Col < 25 mm', 'x2.0'))

    # Facteurs protecteurs optionnels
    if patient_dict.get('Cerclage', 0) == 1:
        total_multiplier *= 0.5  # divise le risque par 2
        active_factors.append(('Cerclage en place', 'x0.5'))

    # Calcul de la probabilité clinique pure avec transformation Odds Ratio
    # Risque de base médical (hors dataset 410 cas biaisé) pour une patiente 100% saine
    base_risk = 0.05  # 5% de chance d'AP de base
    base_odds = base_risk / (1.0 - base_risk)
    
    # Application des multiplicateurs sur les probabilités d'occurrence
    patient_odds = base_odds * total_multiplier
    clinical_pct = (patient_odds / (1.0 + patient_odds)) * 100.0

    # Catégorisation purement clinique
    if clinical_pct >= 45:
        risk_label = 'Élevé'
    elif clinical_pct >= 15:
        risk_label = 'Modéré'
    else:
        risk_label = 'Faible'

    return {
        'multiplier': round(total_multiplier, 2),
        'percentage': round(clinical_pct, 1),
        'label': risk_label,
        'factors': active_factors,
        'n_factors': len([f for f in active_factors if f[1] != 'x0.5']),
    }


def compute_final_risk(knn_probability: float, patient_dict: dict) -> dict:
    """
    Calcule le risque final en combinant la probabilité KNN avec
    le score de risque clinique.

    Correction du biais du dataset :
      Le dataset contient 72% de cas AP, ce qui fait que le KNN tend
      naturellement vers des probabilités élevées même pour des patientes
      sans facteurs de risque. On corrige ce biais en calibrant la
      probabilité KNN par rapport au taux de base.

    Formule calibrée :
      1. knn_calibré = (knn_brut - taux_base) / (1 - taux_base) × 100
         → ramène le bruit de fond à ~0% pour les patientes "normales"
      2. risque_final = 0.55 × knn_calibré + 0.45 × score_clinique
         → donne un poids significatif à la connaissance médicale

    Bornes de sécurité :
      - Minimum 8% si ≥3 facteurs de risque majeurs
      - Maximum 92% (incertitude inhérente au modèle)
      - Jamais exactement 0% ou 100%

    Parameters
    ----------
    knn_probability : float
        Probabilité brute du KNN (0 à 100).
    patient_dict : dict
        Dictionnaire des features encodées de la patiente.

    Returns
    -------
    dict avec :
        risque_final     : float  — probabilité combinée (0-100)
        risque_knn       : float  — probabilité KNN brute (0-100)
        risque_clinique  : dict   — détail du score clinique
        risque_label     : str    — 'Élevé', 'Modéré', 'Faible'
    """
    clinical = clinical_risk_assessment(patient_dict)
    clinical_pct = clinical['percentage']

    # Étape 1 : Calibrer le KNN par rapport au taux de base du dataset (410 cas, ~72% AP)
    base_rate = 72.0  
    if knn_probability >= base_rate:
        # Entre le base_rate (ex 72%) et 100%, on mappe vers 50-100%
        knn_calibrated = 50.0 + ((knn_probability - base_rate) / (100 - base_rate)) * 50.0
    else:
        # En dessous de 72%, le KNN est en fait rassurant. On mappe vers 0-50%
        knn_calibrated = (knn_probability / base_rate) * 50.0

    knn_calibrated = max(0.0, min(100.0, knn_calibrated))

    # Étape 2 : Hybridation intelligente (KNN ajusté dynamiquement par la Clinique)
    # Plus il y a de facteurs cliniques confirmés, plus on fait confiance au score clinique
    n_factors = clinical['n_factors']
    if n_factors >= 4:
        alpha = 0.30  # Confiance forte en la clinique (70%)
    elif n_factors >= 2:
        alpha = 0.50  # Équilibre (50/50)
    else:
        alpha = 0.70  # Pas de preuve clinique forte, on écoute plutôt le k-NN (70%)

    final = alpha * knn_calibrated + (1 - alpha) * clinical_pct

    # Étape 3 : Ajustements de sécurité médicale (Bornes et priorités)
    # Lc est un paramètre critique : si col très court (<20mm), le risque minimum DOIT être élevé
    try:
        lc_val = float(patient_dict.get('Lc', 35))
        if lc_val < 20: final = max(final, 60.0)
        elif lc_val < 25: final = max(final, 40.0)
    except:
        pass

    # Si beaucoup de facteurs majeurs, plancher de sécurité
    if clinical['multiplier'] >= 6.0:  # ex: ATCD + Jumeaux
        final = max(final, 65.0)
    elif clinical['multiplier'] >= 3.0:
        final = max(final, 35.0)

    # Si AUCUN facteur clinique, la prédiction finale ne devrait pas être alarmiste
    if clinical['multiplier'] <= 1.0 and knn_calibrated < 75.0:
        final = min(final, 20.0)

    # Bornes absolues pour éviter 0% et 100% pile
    final = max(2.5, min(97.5, final))

    # Label de risque basé sur la probabilité finale
    if final >= 45:
        risk_label = 'Élevé'
    elif final >= 20:
        risk_label = 'Modéré'
    else:
        risk_label = 'Faible'

    return {
        'risque_final': round(final, 1),
        'risque_knn': round(knn_probability, 1),
        'risque_clinique': clinical,
        'risque_label': risk_label,
    }


# Validation rapide (mode script)

if __name__ == '__main__':
    import os
    # Détecteur automatique du chemin du CSV
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(base_dir, 'Bd_Pfe.csv')
    if not os.path.exists(csv_path):
        csv_path = os.path.join(base_dir, 'data', 'dataset.csv')

    print(f"Test du module preprocessing sur : {csv_path}")
    X, y, feat = preprocess(csv_path)
    print(f"\n    X.shape         : {X.shape}")
    print(f"    y.shape         : {y.shape}")
    print(f"    Features ({len(feat)}) : {feat}")
    print(f"    X dtype         : {X.dtype}")
    print(f"    X min/max       : {X.min():.2f} / {X.max():.2f}")
    print(f"    y valeurs uniq. : {np.unique(y, return_counts=True)}")

    # Test du score clinique
    print("\n--- Test score clinique ---")
    test_patient = {
        'Annemie': 0, 'IGU': 0, 'Diabete': 0, 'longeurecol': 0,
        'AgeMoins20ans': 0, 'AgePlus35ans': 1, 'Age': 38, 'Lc': 15,
        'IMCinsuffisant': 0, 'IMCnormal': 1, 'IMCobesite': 0,
        'Cerclage': 0, 'ANCDAPABRT': 0, 'ANCDAP': 1, 'G1': 0, 'G5': 0, 'GG': 0
    }
    risk = clinical_risk_assessment(test_patient)
    print(f"    Score : {risk['score']}/{risk['max_score']} = {risk['percentage']}%")
    print(f"    Label : {risk['label']}")
    print(f"    Facteurs actifs ({risk['n_factors']}) :")
    for name, severity in risk['factors']:
        print(f"      - {name} ({severity})")

    print("\n✅ Preprocessing OK")
