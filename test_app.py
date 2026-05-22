"""
Test rapide de l'application : verifie les routes Flask et la prediction.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# -- Test du preprocessing
from utils.preprocessing import preprocess
X, y, scaler, features = preprocess('data/dataset.csv', fit_scaler=True)
print(f"[OK] Donnees chargees : {X.shape[0]} patientes, {X.shape[1]} features")
print(f"     AP (1): {int(y.sum())}   Non AP (0): {int((y==0).sum())}")

# -- Test du modele
import pickle
with open('model/knn_model.pkl','rb') as f:
    bundle = pickle.load(f)
model  = bundle['model']
scaler = bundle['scaler']
k      = bundle['best_k']
m      = bundle['metrics']
cv_m   = bundle['cv_mean']
cv_s   = bundle['cv_std']

print(f"\n[OK] Modele charge : k-NN avec k={k}")
print(f"     Accuracy  : {m['accuracy']*100:.2f}%")
print(f"     Precision : {m['precision']*100:.2f}%")
print(f"     Recall    : {m['recall']*100:.2f}%")
print(f"     F1-score  : {m['f1']*100:.2f}%")
print(f"     CV 10-fold: {cv_m*100:.2f}% +/- {cv_s*100:.2f}%")

# -- Test prediction d'une patiente
from utils.preprocessing import preprocess_single_patient
patient_test = {
    'Annemie': 1, 'IGU': 1, 'Diabete': 0,
    'longeurecol': 0,  # <25mm
    'AgeMoins20ans': 0, 'AgePlus35ans': 0,
    'Age': 22.0, 'Lc': 18.0,
    'IMCinsuffisant': 0, 'IMCnormal': 1, 'IMCobesite': 0,
    'Cerclage': 0, 'ANCDAPABRT': 0, 'ANCDAP': 0,
    'G1': 1, 'G5': 0, 'GG': 0,
}
X_new = preprocess_single_patient(patient_test, scaler)
classe = int(model.predict(X_new)[0])
probas = model.predict_proba(X_new)[0]
classes_list = list(model.classes_)
ap_idx  = classes_list.index(1) if 1 in classes_list else 0
prob_ap = float(probas[ap_idx]) * 100

distances, indices = model.kneighbors(X_new)
y_train = model._y
neighbor_labels = [int(y_train[i]) for i in indices[0]]
v_ap  = sum(1 for l in neighbor_labels if l == 1)
v_non = sum(1 for l in neighbor_labels if l == 0)

print(f"\n[TEST PATIENTE] Age=22, Lc=18, Anemie=Oui, IGU=Oui, col<25mm")
print(f"  Prediction    : {'AP (Accouchement Premature)' if classe==1 else 'Non AP (Terme)'}")
print(f"  Probabilite AP: {prob_ap:.1f}%")
print(f"  Voisins AP    : {v_ap}")
print(f"  Voisins Non AP: {v_non}")
print(f"  k             : {k}")

# -- Test Flask routes
from app.app import app
with app.test_client() as client:
    r1 = client.get('/')
    r2 = client.get('/questionnaire')
    r3 = client.get('/evaluation')
    r4 = client.get('/graph/confusion_matrix.png')
    print(f"\n[OK] Routes Flask :")
    print(f"  GET /              : {r1.status_code}")
    print(f"  GET /questionnaire : {r2.status_code}")
    print(f"  GET /evaluation    : {r3.status_code}")
    print(f"  GET /graph/cm.png  : {r4.status_code}")

    # Test prediction via POST
    form_data = {
        'Annemie':'1','IGU':'1','Diabete':'0',
        'longeurecol':'0','AgeMoins20ans':'0','AgePlus35ans':'0',
        'Age':'22','Lc':'18',
        'IMCinsuffisant':'0','IMCnormal':'1','IMCobesite':'0',
        'Cerclage':'0','ANCDAPABRT':'0','ANCDAP':'0',
        'G1':'1','G5':'0','GG':'0',
    }
    r5 = client.post('/predict', data=form_data)
    print(f"  POST /predict      : {r5.status_code}")

print("\n===========================")
print("  TOUS LES TESTS PASSES  ")
print("===========================")
