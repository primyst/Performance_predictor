from sklearn.linear_model import LogisticRegression
import numpy as np

X = np.array([[10], [20], [30], [40], [50], [60], [70], [80], [90], [100]])
y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])

model = LogisticRegression()
model.fit(X, y)

hours_studied = int(input("📘 How many hours did the student study (0-100)? "))

prediction = model.predict([[hours_studied]])[0]
probability = model.predict_proba([[hours_studied]])[0][1]

print(f"\n✅ Hours Studied: {hours_studied}")
print(f"🧠 Prediction: {'PASS ✅' if prediction == 1 else 'FAIL ❌'}")
print(f"📊 Confidence: {probability * 100:.2f}%")