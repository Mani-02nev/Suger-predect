import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("diabetes.csv")

# Clean data
for col in ['Glucose', 'BloodPressure', 'BMI']:
    df[col] = df[col].replace(0, df[col].median())

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = RandomForestClassifier()
model.fit(X_train, y_train)

acc = accuracy_score(y_test, model.predict(X_test))

# Save everything in ONE file
pickle.dump({
    "model": model,
    "scaler": scaler,
    "accuracy": acc
}, open("model.pkl", "wb"))

print("Saved model.pkl with accuracy:", acc)