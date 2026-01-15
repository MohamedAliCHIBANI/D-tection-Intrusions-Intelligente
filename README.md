# IDS — Détection d'Attaques Réseau

Ce projet est un Système de Détection d'Intrusion (IDS) basé sur l'apprentissage automatique (Machine Learning). Il analyse des flux de trafic réseau (au format Parquet ou CSV) pour classifier les activités comme bénignes ou malveillantes (DoS, DDoS, PortScan, etc.).

Le projet inclut des scripts d'entraînement pour divers modèles et une interface web interactive réalisée avec Streamlit pour la visualisation et la détection en temps réel.

## Structure du Projet

*   **Données** : Fichiers `.parquet` contenant les datasets (Benign, DoS, DDoS, etc.) issus de [CICIDS2017](https://www.kaggle.com/datasets/cicdataset/cicids2017).
*   **Scripts d'Entraînement** : `train_*.py` (ex: `train_randomforest.py`, `train_xgboost.py`) pour entraîner les différents algorithmes.
*   **Utilitaires** : `train_utils.py` contient les fonctions partagées pour le chargement des données et l'évaluation des modèles.
*   **Interface Web** : `streamlit_app.py` lance l'application de démonstration.
*   **Modèles Entraînés** : Fichiers `.joblib` sauvegardant les modèles et scalers.

## Installation

Il est recommandé d'utiliser un environnement virtuel Python pour isoler les dépendances.

1.  **Prérequis**
    *   Python 3.8+ installé.

2.  **Création de l'environnement virtuel (optionnel mais recommandé)**
    ```bash
    # Windows
    python -m venv .venv
    .venv\Scripts\activate

    # Linux/Mac
    python3 -m venv .venv
    source .venv/bin/activate
    ```

3.  **Installation des dépendances**
    Installez les bibliothèques nécessaires listées dans `requirements.txt` :
    ```bash
    pip install -r requirements.txt
    ```

## Utilisation

### 1. Entraînement des Modèles

Si vous souhaitez réentraîner les modèles (par exemple Random Forest ou XGBoost), exécutez l'un des scripts d'entraînement :

```bash
python train_rf.py
# ou
python train_xgboost.py
# etc.
```

Cela générera les fichiers `.joblib` (modèle et scaler) ainsi que des graphiques de performance (courbes ROC/PR) et des fichiers JSON de métriques.

### 2. Lancer l'Application Web

Pour utiliser l'interface de détection :

```bash
streamlit run streamlit_app.py
```

Une fois lancée :
1.  Ouvrez votre navigateur à l'adresse indiquée (généralement `http://localhost:8501`).
2.  Indiquez le chemin vers le modèle et le scaler `.joblib` que vous souhaitez utiliser (par défaut `model_randomforest.joblib` et `scaler_randomforest.joblib`).
3.  Chargez un fichier de trafic (Parquet ou CSV) via l'interface.
4.  Visualisez les alertes et les statistiques de détection.
