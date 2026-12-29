import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load data
data = load_breast_cancer(as_frame=True)
df = data.frame
df['target'] = data.target
X = df.drop('target', axis=1)
y = df['target']

# Preprocess
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
model = LogisticRegression().fit(X_scaled, y)

st.title("🧬 Breast Cancer Prediction")

inputs = {}
for feature in X.columns:
    inputs[feature] = st.slider(feature, float(X[feature].min()), float(X[feature].max()), float(X[feature].mean()))

# Predict
input_df = pd.DataFrame([inputs])
input_scaled = scaler.transform(input_df)
prediction = model.predict(input_scaled)[0]
probability = model.predict_proba(input_scaled)[0][1]

st.subheader("🎯 Prediction")
st.write("🔵 Malignant" if prediction == 0 else "🟢 Benign")
st.write(f"🧪 Probability of being Benign: `{probability:.2f}`")
