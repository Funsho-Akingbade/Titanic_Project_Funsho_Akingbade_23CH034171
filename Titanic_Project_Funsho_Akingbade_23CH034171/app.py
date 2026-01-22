
import streamlit as st
import joblib
import numpy as np

model = joblib.load("model/titanic_survival_model.pkl")

st.title("Titanic Survival Prediction System")

pclass = st.selectbox("Passenger Class", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.number_input("Age", min_value=0.0, max_value=100.0, value=30.0)
fare = st.number_input("Fare", min_value=0.0, value=32.0)
embarked = st.selectbox("Embarked", ["S", "C", "Q"])

sex_val = 1 if sex == "male" else 0
embarked_map = {"S": 0, "C": 1, "Q": 2}
embarked_val = embarked_map[embarked]

features = np.array([[pclass, sex_val, age, fare, embarked_val]])

if st.button("Predict"):
    prediction = model.predict(features)[0]
    if prediction == 1:
        st.success("Survived")
    else:
        st.error("Did Not Survive")
