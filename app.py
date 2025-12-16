import streamlit as st
import pandas as pd
import joblib

# Load models
lr = joblib.load("linear_model.pkl")
dt = joblib.load("decision_tree.pkl")
knn = joblib.load("knn_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("PM2.5 Prediction & Model Comparison")

st.write("Upload future climate data (CSV)")

uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Data Preview")
    st.dataframe(df.head())

    feature_cols = [
        "RH2M",
        "ALLSKY_SFC_SW_DWN",
        "WS2M",
        "T2M",
        "PRECTOTCORR"
    ]

    X = df[feature_cols]
    X_scaled = scaler.transform(X)

    df["PM25_LR"] = lr.predict(X)
    df["PM25_DT"] = dt.predict(X)
    df["PM25_KNN"] = knn.predict(X_scaled)

    st.subheader("Predictions")
    st.dataframe(
        df[["PM25_LR", "PM25_DT", "PM25_KNN"]].head()
    )
