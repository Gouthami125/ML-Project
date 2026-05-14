import pickle
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression

# Load dataset
data = load_breast_cancer()
X = data.data
y = data.target

# Train model
model = LogisticRegression(max_iter=10000)
model.fit(X, y)

# Save model correctly
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved successfully!")