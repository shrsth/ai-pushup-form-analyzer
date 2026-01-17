import cv2
import mediapipe as mp
import numpy as np
import csv
import time
import os

# ------------------ Angle Function ------------------
def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    return np.degrees(np.arccos(cosine))


# ------------------ MediaPipe ------------------
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5,
                    min_tracking_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# ------------------ State ------------------
counter = 0
stage = None
rep_id = 0

pose_frames = 0
POSE_THRESHOLD = 4  # easier to enter push-up mode

# ------------------ CSV ------------------
csv_file = "backend/pushup_data.csv"
file_exists = os.path.isfile(csv_file)
csv_fp = open(csv_file, "a", newline="")
writer = csv.writer(csv_fp)

if not file_exists:
    writer.writerow([
        "timestamp",
        "rep_id",
        "elbow_angle",
        "shoulder_y",
        "hip_y",
        "valid_pose",
        "stage"
    ])

# ------------------ Main Loop ------------------
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(rgb)

    valid_pose = False

    if result.pose_landmarks:
        lm = result.pose_landmarks.landmark

        # -------- Upper-body landmarks ONLY --------
        shoulder = [lm[11].x, lm[11].y]
        elbow = [lm[13].x, lm[13].y]
        wrist = [lm[15].x, lm[15].y]
        hip = [lm[23].x, lm[23].y]

        elbow_angle = calculate_angle(shoulder, elbow, wrist)

        # -------- Upper-body posture check --------
        # shoulders and hips roughly aligned vertically
        if abs(shoulder[1] - hip[1]) < 0.15:
            pose_frames += 1
        else:
            pose_frames = 0

        valid_pose = pose_frames >= POSE_THRESHOLD

        # -------- Rep Logic (Upper-body driven) --------
        if valid_pose:
            if elbow_angle > 155:
                stage = "up"

            if elbow_angle < 90 and stage == "up":
                stage = "down"
                counter += 1
                rep_id += 1

        # -------- Log data --------
        writer.writerow([
            time.time(),
            rep_id,
            round(elbow_angle, 2),
            round(shoulder[1], 4),
            round(hip[1], 4),
            int(valid_pose),
            stage
        ])

        # -------- Display --------
        mp_draw.draw_landmarks(frame, result.pose_landmarks,
                               mp_pose.POSE_CONNECTIONS)

        cv2.putText(frame, f"Reps: {counter}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3)

        status = "PUSH-UP MODE" if valid_pose else "ADJUST UPPER BODY"
        color = (0,255,0) if valid_pose else (0,0,255)

        cv2.putText(frame, status, (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

        cv2.putText(frame, f"Elbow: {int(elbow_angle)}", (20, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)

    cv2.imshow("Push-up Detector (Upper-body)", frame)

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

csv_fp.close()
cap.release()
cv2.destroyAllWindows()
