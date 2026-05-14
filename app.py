import streamlit as st
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

st.title("Breast Cancer ANN - 8 Features Only")

# Train on 8 features ONLY - no hidden features
@st.cache_resource
def get_model():
    data = load_breast_cancer()
    features = ['mean radius', 'mean texture', 'mean perimeter', 'mean area',
                'mean smoothness', 'mean compactness', 'mean concavity', 'mean symmetry']

    df = pd.DataFrame(data.data, columns=data.feature_names)
    X = df[features].values # ONLY 8 COLUMNS
    y = data.target # 0=Malignant, 1=Benign

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = MLPClassifier(hidden_layer_sizes=(10,5), max_iter=2000, random_state=42)
    model.fit(X_scaled, y)

    # Get a real benign sample for defaults
    benign_sample = df[data.target == 1][features].iloc[0].tolist()
    return model, scaler, features, benign_sample

model, scaler, features, defaults = get_model()

st.write("Defaults = Real Benign Patient #357 from dataset")

inputs = []
for i, f in enumerate(features):
    val = st.number_input(f, value=float(defaults[i]), format="%.2f")
    inputs.append(val)

if st.button("Predict"):
    X_new = scaler.transform([inputs])
    pred = model.predict(X_new)[0]
    prob = model.predict_proba(X_new)[0]

    if pred == 1:
        st.success(f"✅ BENIGN - {prob[1]:.1%}")
    else:
        st.error(f"❌ MALIGNANT - {prob[0]:.1%}")