import pandas as pd
import numpy as np

# ------------------ Load Data ------------------
df = pd.read_csv("backend/pushup_data.csv")

# ------------------ Basic Cleaning ------------------
df = df.dropna()
df = df[(df["elbow_angle"] > 15) & (df["elbow_angle"] < 185)]

print(f"Frames after cleaning: {len(df)}")

angles = df["elbow_angle"].values
timestamps = df["timestamp"].values
shoulder_y = df["shoulder_y"].values

# ------------------ Detect Rep Boundaries ------------------
# A rep = one local minimum in elbow angle
rep_indices = []

for i in range(1, len(angles) - 1):
    if angles[i] < angles[i - 1] and angles[i] < angles[i + 1] and angles[i] < 100:
        rep_indices.append(i)

print(f"Detected potential reps: {len(rep_indices)}")

# ------------------ Extract Rep Features ------------------
rep_features = []

WINDOW = 15  # frames around minimum

for rep_id, idx in enumerate(rep_indices, start=1):
    start = max(0, idx - WINDOW)
    end = min(len(df), idx + WINDOW)

    elbow_segment = angles[start:end]
    shoulder_segment = shoulder_y[start:end]
    time_segment = timestamps[start:end]

    if len(elbow_segment) < 10:
        continue

    duration = time_segment[-1] - time_segment[0]

    rep_features.append({
        "rep_id": rep_id,
        "min_elbow": elbow_segment.min(),
        "max_elbow": elbow_segment.max(),
        "elbow_range": elbow_segment.max() - elbow_segment.min(),
        "avg_elbow": elbow_segment.mean(),
        "shoulder_drop": shoulder_segment.max() - shoulder_segment.min(),
        "duration": duration
    })

features_df = pd.DataFrame(rep_features)

# ------------------ Save ------------------
features_df.to_csv("backend/pushup_rep_features.csv", index=False)

print("Saved rep-level features → backend/pushup_rep_features.csv")
print(features_df.head())
