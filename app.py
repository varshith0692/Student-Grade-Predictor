import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt


# Title
st.title("🎓 Student Grade Predictor")


# Read Dataset
data = pd.read_csv("student_data.csv")

X = data[['Hours']]
y = data['Marks']


# Train Model
model = LinearRegression()
model.fit(X, y)


# Input
hours = st.number_input(
    "Enter Study Hours",
    min_value=0.0,
    max_value=24.0,
    value=5.0
)


if st.button("Predict"):

    prediction = model.predict(
        pd.DataFrame({'Hours':[hours]})
    )


    st.success(
        f"Predicted Marks : {prediction[0]:.2f}"
    )


    fig, ax = plt.subplots()

    ax.scatter(X,y)

    ax.plot(X,model.predict(X))

    ax.set_xlabel("Hours Studied")

    ax.set_ylabel("Marks")

    ax.set_title("Student Grade Predictor")

    st.pyplot(fig)