"""
app/app.py
Application Flask — Prédiction du risque d'accouchement prématuré.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import joblib
import json
import numpy as np
from flask import (
    Flask, render_template, request, jsonify, redirect, url_for, send_file, session
)
from pymongo import MongoClient
from bson.objectid import ObjectId
from utils.preprocessing import preprocess_single_patient, compute_final_risk

app = Flask(__name__)
app.secret_key = 'pfe_knn_secret_2024'

# Chemins
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'knn_model.pkl')
REPORT_PATH = os.path.join(BASE_DIR, 'model', 'evaluation_report.txt')

# Base de données (MongoDB)
try:
    client = MongoClient('mongodb://localhost:27017/')
    db = client['premaia_db']
    patients_collection = db['patients']
except Exception as e:
    print(f"Erreur de connexion a MongoDB: {e}")


def load_model_bundle():
    """Charge le bundle modèle depuis le fichier knn_model.pkl (joblib)."""
    return joblib.load(MODEL_PATH)


def get_report():
    if os.path.exists(REPORT_PATH):
        with open(REPORT_PATH, 'r', encoding='utf-8') as f:
            return f.read()
    return "Rapport non disponible. Veuillez d'abord entraîner le modèle."


# Routes

@app.route('/')
def root():
    """Redirection vers l'accueil."""
    return redirect(url_for('index'))


@app.route('/accueil')
def index():
    """Page d'accueil."""
    model_ready = os.path.exists(MODEL_PATH)
    metrics = {}
    if model_ready:
        try:
            bundle = load_model_bundle()
            metrics = bundle.get('metrics', {})
            metrics['k']  = bundle.get('best_k', '?')
            metrics['cv'] = f"{bundle.get('cv_mean', 0):.4f} ± {bundle.get('cv_std', 0):.4f}"
        except Exception:
            model_ready = False
    # Vérifier si la patiente est inscrite dans la BDD
    patient_inscrite = 'patient_id' in session
    return render_template('index.html', model_ready=model_ready, metrics=metrics,
                           patient_inscrite=patient_inscrite)

@app.route('/logout')
def logout():
    """Déconnecte la patiente et vide la session."""
    session.pop('patient_id', None)
    return redirect(url_for('index'))

@app.route('/login', methods=['POST'])
def login():
    """Connexion avec Nom, Prénom et Date de naissance."""
    data = request.get_json(silent=True) or {}
    nom = data.get('nom', '').strip()
    prenom = data.get('prenom', '').strip()
    dn = data.get('dn', '').strip()
    
    if not nom or not prenom or not dn:
        return jsonify({'status': 'error', 'message': 'Veuillez remplir tous les champs.'})
        
    patient = patients_collection.find_one({
        'nom': {'$regex': f'^{nom}$', '$options': 'i'},
        'prenom': {'$regex': f'^{prenom}$', '$options': 'i'},
        'dn': dn
    })
    
    if patient:
        session['patient_id'] = str(patient['_id'])
        return jsonify({'status': 'ok'})
    else:
        return jsonify({'status': 'error', 'message': 'Patiente non trouvée. Vérifiez vos informations.'})


@app.route('/questionnaire')
def questionnaire():
    """Formulaire de diagnostic — nécessite une inscription préalable."""
    if not os.path.exists(MODEL_PATH):
        return redirect(url_for('index'))
    # La patiente doit être inscrite dans MongoDB
    if 'patient_id' not in session:
        return redirect(url_for('inscription'))
    
    patient = patients_collection.find_one({'_id': ObjectId(session['patient_id'])})
    if not patient:
        return redirect(url_for('inscription'))
        
    # Convert _id to string for JSON serialization in template if needed
    patient['_id'] = str(patient['_id'])
    
    return render_template('questionnaire.html', patient=patient)


@app.route('/inscription')
def inscription():
    """Page d'inscription de la patiente avec calcul AG et DPA."""
    return render_template('inscription.html')


@app.route('/inscription/submit', methods=['POST'])
def inscription_submit():
    """Enregistre la patiente dans MongoDB et crée la session."""
    data = request.get_json(silent=True) or {}
    
    # Insert or update patient
    result = patients_collection.insert_one(data)
    patient_id = str(result.inserted_id)
    
    # Save patient ID in session
    session['patient_id'] = patient_id
    
    return jsonify({'status': 'ok', 'patient_id': patient_id})


@app.route('/profil')
def profil():
    """Page de profil de la patiente avec ses informations et possibilité de modifier le poids."""
    if 'patient_id' not in session:
        return redirect(url_for('inscription'))
        
    patient = patients_collection.find_one({'_id': ObjectId(session['patient_id'])})
    if not patient:
        session.pop('patient_id', None)
        return redirect(url_for('inscription'))
        
    return render_template('profil.html', patient=patient)

@app.route('/api/update_poids', methods=['POST'])
def update_poids():
    """API pour mettre à jour le poids et recalculer l'IMC depuis la page de profil."""
    if 'patient_id' not in session:
        return jsonify({'status': 'error', 'message': 'Non connecté'}), 401
        
    data = request.get_json(silent=True) or {}
    nouveau_poids = data.get('poids')
    nouvel_imc = data.get('imcVal')
    nouveau_type = data.get('imcType')
    
    if not nouveau_poids:
        return jsonify({'status': 'error', 'message': 'Poids manquant'}), 400
        
    # Validation du type d'IMC pour ML
    imc_insuff = 1 if nouveau_type == 'insuffisant' else 0
    imc_normal = 1 if nouveau_type in ['normal', 'surpoids'] else 0
    imc_obesite = 1 if nouveau_type == 'obesite' else 0
        
    try:
        patients_collection.update_one(
            {'_id': ObjectId(session['patient_id'])},
            {'$set': {
                'poids': nouveau_poids,
                'imcVal': nouvel_imc,
                'imcType': nouveau_type,
                'imcInsuff': imc_insuff,
                'imcNormal': imc_normal,
                'imcObesite': imc_obesite
            }}
        )
        return jsonify({'status': 'success'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/update_tel', methods=['POST'])
def update_tel():
    """API pour mettre à jour le téléphone depuis la page de profil."""
    if 'patient_id' not in session:
        return jsonify({'status': 'error', 'message': 'Non connecté'}), 401
        
    data = request.get_json(silent=True) or {}
    nouveau_tel = data.get('tel')
    
    if not nouveau_tel:
        return jsonify({'status': 'error', 'message': 'Téléphone manquant'}), 400
        
    try:
        patients_collection.update_one(
            {'_id': ObjectId(session['patient_id'])},
            {'$set': {'tel': nouveau_tel}}
        )
        return jsonify({'status': 'success'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/predict', methods=['POST'])
def predict():
    """Endpoint de prédiction — combine la probabilité KNN avec le score clinique."""
    try:
        bundle = load_model_bundle()
        model  = bundle['model']
        scaler = bundle['scaler']

        def get_bin(key):
            val = request.form.get(key, '0')
            return 1 if val in ('1', 'oui', 'Oui', 'OUI', 'on') else 0

        patient_dict = {
            'Annemie'      : get_bin('Annemie'),
            'IGU'          : get_bin('IGU'),
            'Diabete'      : get_bin('Diabete'),
            'longeurecol'  : int(request.form.get('longeurecol', '0')),
            'AgeMoins20ans': int(request.form.get('AgeMoins20ans', '0')),
            'AgePlus35ans' : int(request.form.get('AgePlus35ans', '0')),
            'Age'          : float(request.form.get('Age', '28')),
            'Lc'           : float(request.form.get('Lc', '20')),
            'IMCinsuffisant': get_bin('IMCinsuffisant'),
            'IMCnormal'    : get_bin('IMCnormal'),
            'IMCobesite'   : get_bin('IMCobesite'),
            'Cerclage'     : get_bin('Cerclage'),
            'ANCDAPABRT'   : get_bin('ANCDAPABRT'),
            'ANCDAP'       : get_bin('ANCDAP'),
            'G1'           : get_bin('G1'),
            'G5'           : get_bin('G5'),
            'GG'           : get_bin('GG'),
        }

        # Normalisation (sans poids artificiels)
        X_new = preprocess_single_patient(patient_dict, scaler)

        # Probabilité brute du KNN
        probas = model.predict_proba(X_new)[0]
        classes_list = list(model.classes_)
        ap_idx   = classes_list.index(1) if 1 in classes_list else 0
        prob_knn = float(probas[ap_idx]) * 100

        # Risque combiné KNN (70%) + Clinique (30%)
        risk_result = compute_final_risk(prob_knn, patient_dict)

        # Classe déterminée par le risque final
        classe = 1 if risk_result['risque_final'] >= 50 else 0

        # Voisins KNN pour la visualisation
        k = model.n_neighbors
        distances, indices = model.kneighbors(X_new)
        y_train = model._y
        neighbor_labels = [int(y_train[i]) for i in indices[0]]
        voisins_ap     = sum(1 for l in neighbor_labels if l == 1)
        voisins_non_ap = sum(1 for l in neighbor_labels if l == 0)

        result = {
            'prediction'      : 'AP' if classe == 1 else 'Non AP',
            'probabilite'     : risk_result['risque_final'],
            'risque_knn'      : risk_result['risque_knn'],
            'risque_clinique' : risk_result['risque_clinique'],
            'risque_label'    : risk_result['risque_label'],
            'voisins_ap'      : voisins_ap,
            'voisins_non_ap'  : voisins_non_ap,
            'k'               : k,
            'classe'          : classe,
            'patient'         : patient_dict,
        }

        return render_template('result.html', result=result)

    except FileNotFoundError:
        return render_template('error.html',
            msg="Modèle introuvable. Veuillez d'abord entraîner le modèle.")
    except Exception as e:
        return render_template('error.html', msg=f"Erreur : {str(e)}")


@app.route('/graph/<name>')
def serve_graph(name):
    """Sert les images PNG générées dans model/."""
    allowed = {
        'confusion_matrix.png', 'metrics_bar.png', 'k_selection.png',
        'class_distribution.png',
        'k_selection_euclidean.png', 'k_selection_manhattan.png',
    }
    if name not in allowed:
        return "Fichier non autorisé", 403
    graph_path = os.path.join(BASE_DIR, 'model', name)
    if not os.path.exists(graph_path):
        return "Graphique non disponible", 404
    return send_file(graph_path, mimetype='image/png')


@app.route('/evaluation')
def evaluation():
    """Page d'évaluation du modèle."""
    if not os.path.exists(MODEL_PATH):
        return redirect(url_for('index'))
    bundle = load_model_bundle()
    metrics = bundle.get('metrics', {})
    best_params = bundle.get('best_params', {})
    metrics['k']         = bundle.get('best_k', '?')
    metrics['metric']    = best_params.get('metric', 'euclidean')
    metrics['weights']   = best_params.get('weights', 'uniform')
    metrics['cv_mean']   = round(bundle.get('cv_mean', 0) * 100, 2)
    metrics['cv_std']    = round(bundle.get('cv_std', 0) * 100, 2)
    metrics['cv_f1']     = round(bundle.get('cv_f1_mean', 0) * 100, 2)
    metrics['cv_f1_std'] = round(bundle.get('cv_f1_std', 0) * 100, 2)
    metrics['smote']     = bundle.get('smote_used', False)
    metrics['train_size']= bundle.get('train_size', '?')
    metrics['test_size'] = bundle.get('test_size', '?')
    conf   = bundle.get('confusion', {})
    report = get_report()

    # CHARGEMENT DES 410 CAS POUR LA TABLE (Demande utilisateur)
    csv_path = os.path.join(os.path.dirname(MODEL_PATH), '..', 'Bd_Pfe.csv')
    cases_list = []
    try:
        import pandas as pd
        from utils.preprocessing import load_and_clean
        df = load_and_clean(csv_path)
        model = bundle['model']
        scaler = bundle['scaler']
        
        # On va iterer sur chaque ligne pour calculer le risque final
        for idx, row in df.iterrows():
            patient_dict = row.to_dict()
            X_new = preprocess_single_patient(patient_dict, scaler)
            probas = model.predict_proba(X_new)[0]
            classes_list = list(model.classes_)
            ap_idx = classes_list.index(1) if 1 in classes_list else 0
            prob_knn = float(probas[ap_idx]) * 100
            
            risk_result = compute_final_risk(prob_knn, patient_dict)
            
            def is_yes(val):
                if pd.isna(val): return False
                s = str(val).strip().lower()
                return s in ['1', 'oui', 'yes']
                
            cases_list.append({
                'id': idx + 1,
                'age': patient_dict.get('Age', '?'),
                'jumeaux': 'Oui' if is_yes(patient_dict.get('GG')) else 'Non',
                'col': '< 25mm' if (str(patient_dict.get('longeurecol', '1')).lower() in ['0', '<25mm', '<25', '< 25mm']) else '> 25mm',
                'target_reel': 'AP' if is_yes(patient_dict.get('Ap', 0)) else 'Non AP',
                'risque_percentage': risk_result['risque_final'],
                'risque_label': risk_result['risque_label']
            })
            
    except Exception as e:
        print(f"Erreur lors du calcul des cas: {e}")

    return render_template('evaluation.html', metrics=metrics,
                           confusion=conf, report=report, cases_list=cases_list)


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API JSON pour prédiction externe — retourne le risque combiné."""
    try:
        data   = request.get_json()
        bundle = load_model_bundle()
        model  = bundle['model']
        scaler = bundle['scaler']

        X_new = preprocess_single_patient(data, scaler)

        # Probabilité brute du KNN
        probas = model.predict_proba(X_new)[0]
        classes_list = list(model.classes_)
        ap_idx  = classes_list.index(1) if 1 in classes_list else 0
        prob_knn = float(probas[ap_idx]) * 100

        # Risque combiné KNN + Clinique
        risk_result = compute_final_risk(prob_knn, data)
        classe = 1 if risk_result['risque_final'] >= 50 else 0

        # Voisins KNN
        distances, indices = model.kneighbors(X_new)
        y_train = model._y
        neighbor_labels = [int(y_train[i]) for i in indices[0]]
        voisins_ap     = sum(1 for l in neighbor_labels if l == 1)
        voisins_non_ap = sum(1 for l in neighbor_labels if l == 0)

        return jsonify({
            'prediction'      : 'AP' if classe == 1 else 'Non AP',
            'probabilite'     : risk_result['risque_final'],
            'risque_knn'      : risk_result['risque_knn'],
            'risque_clinique' : risk_result['risque_clinique']['percentage'],
            'risque_label'    : risk_result['risque_label'],
            'facteurs_risque' : [f[0] for f in risk_result['risque_clinique']['factors'] if f[1] != 'x0.5'],
            'voisins_ap'      : voisins_ap,
            'voisins_non_ap'  : voisins_non_ap,
            'k'               : model.n_neighbors,
            'status'          : 'success'
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


if __name__ == '__main__':
    if not os.path.exists(MODEL_PATH):
        print("⚠️  AVERTISSEMENT : Modèle non trouvé.")
        print("    Exécutez d'abord : python model/train_model.py")
    app.run(debug=True, host='0.0.0.0', port=5001)
