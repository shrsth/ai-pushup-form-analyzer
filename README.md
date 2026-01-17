# Computer Vision–Based Push-up Form Analysis

An end-to-end **Computer Vision + Machine Learning** system that analyzes **push-up form in real time** using a webcam. The system goes beyond simple repetition counting by evaluating **movement quality**, providing **explainable coaching feedback**, confidence scores, and **session-level analytics**.

This project is designed as a **real Computer Vision + ML pipeline**, not a demo or tutorial implementation.

---

## 🚀 Project Highlights

* Real-time push-up detection using **MediaPipe Pose** and **OpenCV**
* Rep segmentation using a **finite state machine**
* **Rep-level feature engineering** (not frame-level heuristics)
* **Random Forest classifier** for form quality evaluation
* **Explainable feedback** based on biomechanical feature attribution
* **Confidence scoring** for each repetition
* Automatic **session summary & CSV persistence**

---

## 🧠 Core Idea

Most fitness apps only count repetitions.

This system evaluates **how well** a push-up is performed by:

1. Tracking upper-body joints from a side view
2. Segmenting individual push-ups from continuous motion
3. Extracting biomechanical features per repetition
4. Classifying repetition quality using machine learning
5. Explaining *why* a rep was classified as good or bad

---

## 🏗️ System Architecture

```
Webcam
  ↓
MediaPipe Pose (Skeletal Tracking)
  ↓
State Machine (Rep Segmentation)
  ↓
Rep-Level Feature Engineering
  ↓
Random Forest Classifier
  ↓
Explainable Feedback + Confidence
  ↓
Session Analytics + CSV Logging
```

---

## 📊 Rep-Level Features

Each push-up repetition is summarized using the following features:

* `min_elbow` – minimum elbow angle (depth)
* `max_elbow` – maximum elbow angle
* `elbow_range` – range of motion
* `avg_elbow` – average elbow angle
* `shoulder_drop` – vertical shoulder displacement
* `duration` – time taken for one repetition

These features are extracted **only after a full rep completes**, reducing noise and improving ML reliability.

---

## 🤖 Machine Learning

* **Baseline model:** Logistic Regression
* **Current model:** Random Forest Classifier
* **Why Random Forest:**

  * Handles non-linear relationships between biomechanical features
  * More robust to variation in tempo and depth

The model predicts:

* `GOOD`
* `BAD`
* `UNCERTAIN`

Each prediction includes a **confidence score (0–100%)**.

---

## 🧩 Explainable Feedback

For `BAD` repetitions, the system explains *why* the rep failed using feature attribution rules:

Examples:

* "Insufficient depth"
* "Rushed tempo"
* "Chest not lowered enough"
* "Limited range of motion"

ML decides **what** the quality is; rule-based attribution explains **why**.

---

## 📁 Session Analytics & Persistence

At the end of each workout (on pressing `q`):

* A session CSV file is automatically saved
* Location:

```
backend/sessions/session_YYYYMMDD_HHMMSS.csv
```

Each row contains:

* `rep_id`
* `label` (GOOD / BAD / UNCERTAIN)
* `confidence`
* `min_elbow`
* `duration`
* `reason` (if BAD)

This enables:

* Offline analysis
* Future retraining
* Frontend / dashboard integration

---

## 📂 Project Structure

```
Fitness_App/
├── backend/
│   ├── live_pushup_ml.py
│   ├── pushup_logger.py
│   ├── feature_engineering.py
│   ├── train_pushup_model.py
│   ├── train_random_forest.py
│   ├── feature_importance.py
│   ├── pushup_rf_model.pkl
│   ├── pushup_model.pkl
│   ├── pushup_scaler.pkl
│   ├── pushup_rep_features.csv
│   ├── pushup_data.csv
│   └── sessions/
│       └── session_*.csv
├── venv/
└── README.md
```

---

## ▶️ How to Run

```bash
cd Fitness_App
venv\Scripts\activate
python backend/live_pushup_ml.py
```

* Perform push-ups in **side view**
* Press **`q`** to end the session and save analytics

---

## 📌 Current Version

**v1.5**

* Random Forest live inference
* Explainable rep-level feedback
* Confidence scoring
* Session summary + CSV persistence

---

## 🧠 Notes & Limitations

* Side-view camera only (front view not supported)
* Focuses on upper-body mechanics
* Data collection is optional and incremental
* Designed for clarity, robustness, and explainability over raw accuracy

---

## 📈 Future Extensions (Optional)

* Flutter frontend
* Multi-session analytics
* Adaptive thresholds per user
* Additional exercises

---

This project prioritizes **clean ML design**, **interpretability**, and **real-world robustness** over flashy but fragile techniques.
