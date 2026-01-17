import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import joblib

# ------------------ Load Data ------------------
df = pd.read_csv("backend/pushup_rep_features.csv")

X = df.drop(columns=["rep_id", "label"])
y = df["label"]

# ------------------ Scale Features ------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ------------------ Train/Test Split ------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.25, random_state=42
)

# ------------------ Train Model ------------------
model = LogisticRegression()
model.fit(X_train, y_train)

# ------------------ Evaluate ------------------
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ------------------ Save Model ------------------
joblib.dump(model, "backend/pushup_model.pkl")
joblib.dump(scaler, "backend/pushup_scaler.pkl")

print("\n✅ Model and scaler saved")
