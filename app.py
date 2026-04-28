import streamlit as st
import numpy as np
import pickle
import matplotlib.pyplot as plt

# Load ONE file
data = pickle.load(open("model.pkl", "rb"))
model = data["model"]
scaler = data["scaler"]
acc = data["accuracy"]

# Page
st.set_page_config(page_title="Diabetes AI", layout="wide")
st.title("🧠 Diabetes Risk Dashboard")

# Sidebar (ONLY 3 inputs)
st.sidebar.header("Patient Input")

glucose = st.sidebar.slider("Glucose", 50, 200, 110)
bmi = st.sidebar.slider("BMI", 10.0, 50.0, 25.0)
age = st.sidebar.slider("Age", 10, 80, 30)

# Prediction
input_data = np.array([[0, glucose, 0, 0, 0, bmi, 0, age]])
input_data = scaler.transform(input_data)

pred = model.predict(input_data)[0]
risk = int(model.predict_proba(input_data)[0][1] * 100)

# KPI
c1, c2, c3 = st.columns(3)
c1.metric("Accuracy", f"{round(acc*100,2)}%")
c2.metric("Risk Score", f"{risk}%")

if pred == 1:
    c3.metric("Result", "High Risk ⚠️")
else:
    c3.metric("Result", "Low Risk ✅")

st.markdown("---")

# Visuals
col1, col2 = st.columns(2)

# 🔴 Risk Bar
with col1:
    st.subheader("Risk Level")

    fig, ax = plt.subplots()
    color = "red" if risk > 60 else "green"

    ax.barh(["Risk"], [risk], color=color)
    ax.set_xlim(0, 100)

    st.pyplot(fig)

# 📊 Input Comparison Chart
with col2:
    st.subheader("Input Overview")

    labels = ["Glucose", "BMI", "Age"]
    values = [glucose, bmi, age]

    fig2, ax2 = plt.subplots()
    ax2.bar(labels, values, color=["orange", "blue", "purple"])

    st.pyplot(fig2)

st.markdown("---")
st.subheader("AI Insight")

if pred == 1:
    st.error("High glucose & BMI indicate higher diabetes risk.")
else:
    st.success("Values are within safe range.")