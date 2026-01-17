import cv2
import mediapipe as mp
import numpy as np
import joblib
import time
import csv
import os
from datetime import datetime

# ------------------ Load ML Model ------------------
model = joblib.load("backend/pushup_rf_model.pkl")

# ------------------ Helper Functions ------------------
def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def is_pushup_context(shoulder, hip, wrist):
    hip_diff = abs(shoulder[1] - hip[1])
    if hip_diff > 0.18:
        return False, hip_diff
    if shoulder[1] > wrist[1]:
        return False, hip_diff
    return True, hip_diff


def explain_bad_rep(features):
    min_elbow, max_elbow, elbow_range, avg_elbow, shoulder_drop, duration = features

    explanations = []
    if min_elbow > 80:
        explanations.append(("Insufficient depth", min_elbow - 80))
    if elbow_range < 85:
        explanations.append(("Limited range of motion", 85 - elbow_range))
    if duration < 1.4:
        explanations.append(("Rushed tempo", 1.4 - duration))
    if shoulder_drop < 0.07:
        explanations.append(("Chest not lowered enough", 0.07 - shoulder_drop))
    if avg_elbow > 145:
        explanations.append(("Poor control at top", avg_elbow - 145))

    if not explanations:
        return "Form inconsistency detected"

    explanations.sort(key=lambda x: x[1], reverse=True)
    return explanations[0][0]


# ------------------ MediaPipe Setup ------------------
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5,
                    min_tracking_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
cv2.namedWindow("AI Push-up Coach (Debug Mode)", cv2.WINDOW_NORMAL)

# ------------------ Rep Tracking ------------------
state = "WAITING"
rep_count = 0

rep_angles = []
rep_shoulders = []
rep_times = []

last_feedback = ""
last_reason = ""

# -------- Session Storage --------
session_results = []
rep_id = 0

UP_THRESHOLD = 150
DOWN_THRESHOLD = 95

# ------------------ Main Loop ------------------
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(rgb)

    elbow_angle = None
    hip_diff = None

    if result.pose_landmarks:
        lm = result.pose_landmarks.landmark

        shoulder = [lm[11].x, lm[11].y]
        elbow = [lm[13].x, lm[13].y]
        wrist = [lm[15].x, lm[15].y]
        hip = [lm[23].x, lm[23].y]

        context_ok, hip_diff = is_pushup_context(shoulder, hip, wrist)

        if not context_ok:
            state = "WAITING"
            rep_angles.clear()
            rep_shoulders.clear()
            rep_times.clear()

        else:
            elbow_angle = calculate_angle(shoulder, elbow, wrist)

            if state != "WAITING":
                rep_angles.append(elbow_angle)
                rep_shoulders.append(shoulder[1])
                rep_times.append(time.time())

            if state == "WAITING" and elbow_angle > UP_THRESHOLD:
                state = "GOING_DOWN"
                rep_angles.clear()
                rep_shoulders.clear()
                rep_times.clear()

            elif state == "GOING_DOWN" and elbow_angle < DOWN_THRESHOLD:
                state = "GOING_UP"

            elif state == "GOING_UP" and elbow_angle > UP_THRESHOLD and len(rep_angles) > 10:
                rep_count += 1
                rep_id += 1

                # -------- Feature Extraction --------
                min_elbow = min(rep_angles)
                max_elbow = max(rep_angles)
                elbow_range = max_elbow - min_elbow
                avg_elbow = np.mean(rep_angles)
                shoulder_drop = max(rep_shoulders) - min(rep_shoulders)
                duration = rep_times[-1] - rep_times[0]

                features = [
                    min_elbow,
                    max_elbow,
                    elbow_range,
                    avg_elbow,
                    shoulder_drop,
                    duration
                ]

                # -------- Inference --------
                good_prob = model.predict_proba([features])[0][1]
                confidence = int(round(good_prob * 100))

                if good_prob > 0.70:
                    label = "GOOD"
                    last_feedback = f"GOOD REP ({confidence}%)"
                    last_reason = ""
                elif good_prob < 0.40:
                    label = "BAD"
                    last_feedback = f"BAD REP ({confidence}%)"
                    last_reason = explain_bad_rep(features)
                else:
                    label = "UNCERTAIN"
                    last_feedback = f"UNCERTAIN REP ({confidence}%)"
                    last_reason = "Focus on form"

                session_results.append({
                    "rep_id": rep_id,
                    "label": label,
                    "confidence": confidence,
                    "min_elbow": round(min_elbow, 2),
                    "duration": round(duration, 2),
                    "reason": last_reason
                })

                state = "WAITING"
                rep_angles.clear()
                rep_shoulders.clear()
                rep_times.clear()

        mp_draw.draw_landmarks(frame, result.pose_landmarks,
                               mp_pose.POSE_CONNECTIONS)

    # ------------------ UI ------------------
    cv2.putText(frame, f"Reps: {rep_count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 3)

    if last_feedback:
        color = (0, 255, 0) if "GOOD" in last_feedback else (0, 0, 255)
        cv2.putText(frame, last_feedback, (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)

        if last_reason:
            cv2.putText(frame, last_reason, (20, 105),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)

    cv2.imshow("AI Push-up Coach (Debug Mode)", frame)

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# ------------------ SAVE SESSION CSV ------------------
if session_results:
    os.makedirs("backend/sessions", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = f"backend/sessions/session_{timestamp}.csv"

    with open(filepath, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["rep_id", "label", "confidence",
                        "min_elbow", "duration", "reason"]
        )
        writer.writeheader()
        writer.writerows(session_results)

    print(f"\n📁 Session saved to: {filepath}")
else:
    print("\nNo reps recorded. Nothing saved.")
