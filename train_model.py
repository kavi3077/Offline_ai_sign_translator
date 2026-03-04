import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
import joblib

X = []
y = []

for file in os.listdir("dataset"):
    label = file.split(".")[0]
    data = np.load(f"dataset/{file}")

    for sample in data:
        X.append(sample)
        y.append(label)

model = RandomForestClassifier()
model.fit(X, y)

if not os.path.exists("model"):
    os.makedirs("model")

joblib.dump(model, "model/sign_model.pkl")

print("Model trained and saved!")
