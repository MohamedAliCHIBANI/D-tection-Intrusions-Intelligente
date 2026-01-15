import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from joblib import load

logging.basicConfig(level=logging.INFO)

DEFAULT_MODEL = "model_randomforest.joblib"
DEFAULT_SCALER = "scaler_randomforest.joblib"


def load_artifacts(model_path: Path, scaler_path: Path):
    model = load(model_path)
    scaler = load(scaler_path)
    return model, scaler


def load_features(file: Path):
    if file.suffix.lower() in [".parquet", ".pq"]:
        df = pd.read_parquet(file)
    else:
        df = pd.read_csv(file)

    y = None
    if "Label" in df.columns:
        y = df["Label"].values
        df = df.drop(columns=["Label"], errors="ignore")
    if "Attack_Type" in df.columns:
        df = df.drop(columns=["Attack_Type"], errors="ignore")

    X = df.select_dtypes(include=[np.number])
    return df, X, y


def predict(model, scaler, X, threshold: float):
    X_scaled = scaler.transform(X)
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X_scaled)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X_scaled)
    else:
        scores = model.predict(X_scaled)
    preds = (scores >= threshold).astype(int)
    return preds, scores


def main():
    st.set_page_config(page_title="IDS Streamlit", layout="wide")
    st.title("IDS — Détection (quasi) temps réel")

    col1, col2 = st.columns(2)
    with col1:
        model_path = st.text_input("Chemin modèle", DEFAULT_MODEL)
    with col2:
        scaler_path = st.text_input("Chemin scaler", DEFAULT_SCALER)

    threshold = st.slider("Seuil d'alerte", 0.0, 1.0, 0.5, 0.01)

    uploaded_file = st.file_uploader("Parquet ou CSV de trafic", type=["parquet", "pq", "csv"], accept_multiple_files=False)

    if uploaded_file is not None:
        # Sauver temporairement
        tmp_path = Path("uploaded_input") / uploaded_file.name
        tmp_path.parent.mkdir(exist_ok=True)
        with open(tmp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        # Chargement artefacts
        try:
            model, scaler = load_artifacts(Path(model_path), Path(scaler_path))
        except Exception as e:
            st.error(f"Impossible de charger modèle/scaler : {e}")
            return

        # Chargement features
        try:
            df_raw, X, y = load_features(tmp_path)
        except Exception as e:
            st.error(f"Erreur lecture fichier : {e}")
            return

        preds, scores = predict(model, scaler, X, threshold)
        alerts = df_raw.copy()
        alerts["score"] = scores
        alerts["pred"] = preds
        if y is not None:
            alerts["Label"] = y

        # Vue tableau des alertes (ordonnées par score desc)
        alerts_sorted = alerts.sort_values(by="score", ascending=False)
        st.subheader("Alertes (top 200)")
        st.dataframe(alerts_sorted.head(200))

        # Stats
        st.subheader("Statistiques")
        st.write(f"Total lignes: {len(alerts)}")
        st.write(f"Alertes (pred=1): {int((alerts['pred'] == 1).sum())}")

        # Graphiques simples
        colg1, colg2 = st.columns(2)
        with colg1:
            st.write("Histogramme des scores")
            st.bar_chart(pd.DataFrame(scores, columns=["score"]))
        with colg2:
            st.write("Répartition prédiction")
            st.bar_chart(alerts["pred"].value_counts())

        # Export CSV/JSON
        colx1, colx2 = st.columns(2)
        with colx1:
            st.download_button(
                "Télécharger alertes CSV",
                alerts_sorted.to_csv(index=False).encode("utf-8"),
                file_name="alerts.csv",
                mime="text/csv",
            )
        with colx2:
            st.download_button(
                "Télécharger alertes JSON",
                alerts_sorted.to_json(orient="records", force_ascii=False, indent=2).encode("utf-8"),
                file_name="alerts.json",
                mime="application/json",
            )

        st.success("Traitement terminé")


if __name__ == "__main__":
    main()
