# 🤱 PrémaIA — Prédiction du Risque d'Accouchement Prématuré

Système intelligent basé sur l'algorithme **k-Nearest Neighbors (k-NN)** pour prédire le risque d'accouchement prématuré à partir de données médicales.

---

## 📋 Prérequis

Avant de lancer l'application, assurez-vous d'avoir installé :

- **Python 3.8+** → [télécharger ici](https://www.python.org/downloads/)
- Les bibliothèques Python nécessaires (voir ci-dessous)

### Installation des dépendances

Ouvrez un terminal dans le dossier du projet et exécutez :

```bash
pip install -r requirements.txt
```

---

## 🚀 Lancement du serveur

### Méthode 1 — Lancement rapide (recommandé)

Ouvrez un terminal dans le dossier `c:\Pfe\Projet` et exécutez :

```bash
python run.py
```

> Cette commande vérifie les données, entraîne le modèle si nécessaire, puis démarre le serveur Flask automatiquement.

---

### Méthode 2 — Lancement direct de Flask

```bash
python app/app.py
```

---

### Méthode 3 — Réentraîner le modèle manuellement

Si vous souhaitez réentraîner le modèle k-NN depuis zéro :

```bash
python model/train_model.py
```

Puis relancer le serveur :

```bash
python app/app.py
```

---

## 🌐 Accès au site web

Une fois le serveur démarré, ouvrez votre navigateur et accédez à :

```
http://127.0.0.1:5000
```

ou bien :

```
http://localhost:5000
```

---

## 📄 Pages disponibles

| Page | Lien | Description |
|------|------|-------------|
| 🏠 Accueil | `http://127.0.0.1:5000/` | Métriques du modèle k-NN |
| 📝 Questionnaire | `http://127.0.0.1:5000/questionnaire` | Formulaire de saisie patient |
| 📊 Évaluation | `http://127.0.0.1:5000/evaluation` | Rapport complet du modèle |

---

## 🛑 Arrêter le serveur

Dans le terminal où le serveur est lancé, appuyez sur :

```
CTRL + C
```

---

## 📁 Structure du projet

```
c:\Pfe\Projet\
│
├── Bd_Pfe.csv                  ← Base de données médicales (410 patientes)
├── run.py                      ← Script de lancement principal
├── requirements.txt            ← Dépendances Python
├── check_model.py              ← Vérification des résultats du modèle
│
├── app/
│   ├── app.py                  ← Application Flask (serveur web)
│   ├── templates/              ← Pages HTML (index, questionnaire, résultat...)
│   └── static/                 ← CSS, JS, images
│
├── model/
│   ├── train_model.py          ← Entraînement du modèle k-NN
│   ├── knn_model.pkl           ← Modèle sauvegardé (généré après entraînement)
│   ├── evaluation_report.txt   ← Rapport d'évaluation
│   ├── confusion_matrix.png    ← Matrice de confusion
│   ├── metrics_bar.png         ← Graphique des métriques
│   └── class_distribution.png ← Distribution avant/après SMOTE
│
├── utils/
│   ├── preprocessing.py        ← Encodage et nettoyage des données
│   └── prediction.py           ← Module de prédiction patient
│
└── data/
    └── dataset.csv             ← Copie du fichier de données
```

---

## 📊 Performances du modèle (dernière version)

| Métrique | Score |
|----------|-------|
| **Accuracy** | 78.0% |
| **Recall AP** *(détection des cas prématurés)* | **81.4%** |
| **Précision AP** | 87.3% |
| **F1-score** | 84.2% |
| **AUC-ROC** | 0.759 |

> Le **Recall** est la métrique la plus importante : il mesure la capacité du modèle à détecter les vrais cas d'accouchement prématuré.

---

## 🔧 En cas de problème

### Le modèle n'existe pas encore
```bash
python model/train_model.py
```

### Vérifier les résultats du modèle
```bash
python check_model.py
```

### Port 5000 déjà utilisé
Modifiez le port dans `app/app.py` (dernière ligne) :
```python
app.run(debug=True, host='0.0.0.0', port=5001)
```
Puis accédez à `http://127.0.0.1:5001`

---

## 👨‍💻 Développé dans le cadre d'un Projet de Fin d'Études (PFE)

**Domaine :** Intelligence Artificielle appliquée à la Médecine  
**Algorithme :** k-Nearest Neighbors (k-NN) avec SMOTE et GridSearchCV  
**Dataset :** 410 cas médicaux — Prédiction d'accouchement prématuré
