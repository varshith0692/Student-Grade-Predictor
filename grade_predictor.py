import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Load the dataset
data = pd.read_csv("student_data.csv")

# Independent variable (Hours)
X = data[['Hours']]

# Dependent variable (Marks)
y = data['Marks']

# Create and train the model
model = LinearRegression()
model.fit(X, y)

# Get input from the user
hours = float(input("Enter study hours: "))

# Predict marks
prediction = model.predict([[hours]])

print(f"Predicted Marks: {prediction[0]:.2f}")

# Plot the graph
plt.scatter(X, y)
plt.plot(X, model.predict(X))

plt.xlabel("Hours Studied")
plt.ylabel("Marks")
plt.title("Student Grade Predictor")

plt.show()