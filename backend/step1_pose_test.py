import cv2
import mediapipe as mp
import numpy as np

def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    return np.degrees(np.arccos(cosine))

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5,
                    min_tracking_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

counter = 0
stage = None
pose_frames = 0   # temporal smoothing
POSE_THRESHOLD = 5  # frames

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

        shoulder = [lm[11].x, lm[11].y]
        elbow = [lm[13].x, lm[13].y]
        wrist = [lm[15].x, lm[15].y]

        hip = [lm[23].x, lm[23].y]
        ankle = [lm[27].x, lm[27].y]

        elbow_angle = calculate_angle(shoulder, elbow, wrist)
        body_angle = calculate_angle(shoulder, hip, ankle)

        # -------- Relaxed Pose Validation --------
        if body_angle > 145 and abs(shoulder[1] - hip[1]) < 0.12:
            pose_frames += 1
        else:
            pose_frames = 0

        valid_pose = pose_frames >= POSE_THRESHOLD

        # -------- Rep Logic --------
        if valid_pose:
            if elbow_angle > 155:
                stage = "up"

            if elbow_angle < 90 and stage == "up":
                stage = "down"
                counter += 1

        mp_draw.draw_landmarks(frame, result.pose_landmarks,
                               mp_pose.POSE_CONNECTIONS)

        cv2.putText(frame, f"Reps: {counter}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3)

        cv2.putText(frame, f"Elbow: {int(elbow_angle)}", (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)

        cv2.putText(frame, f"Body: {int(body_angle)}", (20, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)

        status = "PUSH-UP MODE" if valid_pose else "ADJUST POSTURE"
        color = (0,255,0) if valid_pose else (0,0,255)

        cv2.putText(frame, status, (20, 180),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

    cv2.imshow("AI Push-up Detector (Calibrated)", frame)

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
