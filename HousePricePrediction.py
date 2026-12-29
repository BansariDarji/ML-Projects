import streamlit as st
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import fetch_california_housing

# Load dataset and model
data = fetch_california_housing(as_frame=True)
df = data.frame
X = df.drop('MedHouseVal', axis=1)
y = df['MedHouseVal']
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
model = LinearRegression().fit(X_scaled, y)

st.title("🏠 California House Price Predictor")

# Input sliders
inputs = {}
for feature in X.columns:
    val = st.slider(f"{feature}", float(X[feature].min()), float(X[feature].max()), float(X[feature].mean()))
    inputs[feature] = val

# Predict
input_df = pd.DataFrame([inputs])
input_scaled = scaler.transform(input_df)
prediction = model.predict(input_scaled)

st.subheader(f"📈 Predicted House Value: ${prediction[0] * 100000:.2f}")
