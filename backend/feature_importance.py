import pandas as pd
import joblib

# ------------------ Load dataset ------------------
df = pd.read_csv("backend/pushup_rep_features.csv")

X = df.drop(columns=["rep_id", "label"])

# ------------------ Load Random Forest model ------------------
model = joblib.load("backend/pushup_rf_model.pkl")

# ------------------ Feature Importance ------------------
importance_df = pd.DataFrame({
    "feature": X.columns,
    "importance": model.feature_importances_
}).sort_values(by="importance", ascending=False)

print("\nFeature Importance (higher = more important):\n")
print(importance_df)
