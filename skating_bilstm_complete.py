
import os
import cv2
import joblib
import numpy as np
import pandas as pd
import mediapipe as mp
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Bidirectional, LSTM, Dense, Dropout, Masking
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.utils import to_categorical

# ---------------- CONFIG ----------------
CSV_FILE = "real_skating_dataset.csv"
VIDEO_DIR = "videos"
MODEL_FILE = "skating_bilstm.keras"
LABEL_FILE = "skating_label_encoder.pkl"
SCALER_FILE = "skating_scaler.pkl"

SEQ_LEN = 30
NUM_LANDMARKS = 33
FEATURES_PER_LANDMARK = 3
N_FEATURES = NUM_LANDMARKS * FEATURES_PER_LANDMARK

CLASSES = ["Axel", "Flip", "Lutz", "Salchow", "Toe Loop"]

# ---------------- MEDIAPIPE ----------------
mp_pose = mp.solutions.pose

def extract_landmarks_from_frame(frame, pose):
    """Return 33 MediaPipe pose landmarks x,y,z or zeros if not detected."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(rgb)

    if result.pose_landmarks:
        values = []
        for lm in result.pose_landmarks.landmark:
            values.extend([lm.x, lm.y, lm.z])
        return np.array(values, dtype=np.float32)

    return np.zeros(N_FEATURES, dtype=np.float32)


def normalize_pose_sequence(sequence):
    """
    Make the representation more robust to camera position/scale.
    x/y are centered using hip center and scaled by shoulder width.
    """
    seq = np.asarray(sequence, dtype=np.float32).reshape(-1, 33, 3)
    out = seq.copy()

    for t in range(len(seq)):
        hip_center = (seq[t, 23, :2] + seq[t, 24, :2]) / 2.0
        shoulder_dist = np.linalg.norm(seq[t, 11, :2] - seq[t, 12, :2])
        if shoulder_dist < 1e-4:
            shoulder_dist = 1.0

        out[t, :, :2] = (seq[t, :, :2] - hip_center) / shoulder_dist

    return out.reshape(len(seq), N_FEATURES)


def read_video_sequence(video_path, seq_len=SEQ_LEN):
    """Extract a fixed-length sequence from one video."""
    frames = []

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose:

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            lm = extract_landmarks_from_frame(frame, pose)
            if np.any(lm):
                frames.append(lm)

        cap.release()

    if len(frames) < 5:
        return None

    # Uniformly sample frames so every sequence has SEQ_LEN frames.
    idx = np.linspace(0, len(frames) - 1, seq_len).astype(int)
    sequence = np.asarray(frames)[idx]
    return normalize_pose_sequence(sequence)


# ---------------- REAL VIDEO DATASET EXTRACTION ----------------
def extract_dataset_from_videos(video_dir=VIDEO_DIR, output_csv="real_skating_dataset.csv"):
    """
    Extract actual MediaPipe coordinates from videos arranged by class.
    Each video becomes one sequence of SEQ_LEN frames.
    """
    rows = []
    video_dir = Path(video_dir)

    for label in CLASSES:
        class_dir = video_dir / label
        if not class_dir.exists():
            print(f"WARNING: missing folder {class_dir}")
            continue

        videos = list(class_dir.glob("*.mp4")) + list(class_dir.glob("*.avi")) + list(class_dir.glob("*.mov"))
        print(f"{label}: {len(videos)} videos")

        for seq_id, video_path in enumerate(videos):
            print("Processing:", video_path)
            seq = read_video_sequence(video_path)
            if seq is None:
                print("  Skipped: pose not detected sufficiently.")
                continue

            for frame_no in range(SEQ_LEN):
                row = {
                    "sequence_id": f"{label}_{video_path.stem}",
                    "frame": frame_no,
                    "label": label
                }
                for f in range(N_FEATURES):
                    lm = f // 3
                    axis = ["x", "y", "z"][f % 3]
                    row[f"lm{lm}_{axis}"] = float(seq[frame_no, f])
                rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"Saved real dataset to {output_csv}")
    print("Shape:", df.shape)
    return df


# ---------------- CSV -> SEQUENCES ----------------
def load_sequences(csv_file=CSV_FILE):
    df = pd.read_csv(csv_file)

    feature_cols = [f"lm{i}_{axis}" for i in range(33) for axis in ["x", "y", "z"]]

    # Keep complete sequences only and sort frames.
    df = df.sort_values(["sequence_id", "frame"])

    X, y = [], []
    for seq_id, group in df.groupby("sequence_id"):
        if len(group) != SEQ_LEN:
            continue
        group = group.sort_values("frame")
        X.append(group[feature_cols].values.astype(np.float32))
        y.append(group["label"].iloc[0])

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)

    print("Sequences:", X.shape)
    print("Classes:", np.unique(y))
    return X, y


# ---------------- ANGLE CALCULATION ----------------
def angle_3points(a, b, c):
    """Angle ABC in degrees."""
    ba = a - b
    bc = c - b
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom < 1e-8:
        return np.nan
    cosine = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    return np.degrees(np.arccos(cosine))


def calculate_angles(sequence):
    """
    Calculate useful skating posture angles from a normalized
    MediaPipe sequence.

    Returns:
      knee_left/right
      elbow_left/right
      hip_left/right
      shoulder_line
    """
    seq = np.asarray(sequence).reshape(-1, 33, 3)
    results = {
        "left_knee": [],
        "right_knee": [],
        "left_elbow": [],
        "right_elbow": [],
        "left_hip": [],
        "right_hip": [],
        "shoulder_tilt": []
    }

    for p in seq:
        results["left_knee"].append(angle_3points(p[23], p[25], p[27]))
        results["right_knee"].append(angle_3points(p[24], p[26], p[28]))
        results["left_elbow"].append(angle_3points(p[11], p[13], p[15]))
        results["right_elbow"].append(angle_3points(p[12], p[14], p[16]))
        results["left_hip"].append(angle_3points(p[11], p[23], p[25]))
        results["right_hip"].append(angle_3points(p[12], p[24], p[26]))

        shoulder_vec = p[12, :2] - p[11, :2]
        results["shoulder_tilt"].append(
            np.degrees(np.arctan2(shoulder_vec[1], shoulder_vec[0]))
        )

    return {k: np.array(v, dtype=np.float32) for k, v in results.items()}


# ---------------- MODEL ----------------
def build_model():
    model = Sequential([
        Masking(mask_value=0.0, input_shape=(SEQ_LEN, N_FEATURES)),
        Bidirectional(LSTM(128, return_sequences=True)),
        Dropout(0.30),
        Bidirectional(LSTM(64)),
        Dropout(0.30),
        Dense(64, activation="relu"),
        Dropout(0.20),
        Dense(len(CLASSES), activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


# ---------------- TRAINING ----------------
def train():
    X, y = load_sequences()

    if len(X) < 10:
        raise ValueError("Not enough sequences for training.")

    # Encode labels.
    encoder = LabelEncoder()
    encoder.fit(CLASSES)
    y_encoded = encoder.transform(y)
    y_cat = to_categorical(y_encoded, num_classes=len(CLASSES))

    # Split by sequence, not by frame.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_cat, test_size=0.20, random_state=42, stratify=y_encoded
    )

    # Calculate normalization using training data only.
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True) + 1e-7

    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    joblib.dump(
        {"mean": mean, "std": std},
        SCALER_FILE
    )
    joblib.dump(encoder, LABEL_FILE)

    model = build_model()
    model.summary()

    callbacks = [
        EarlyStopping(
            monitor="val_accuracy",
            patience=12,
            restore_best_weights=True
        ),
        ModelCheckpoint(
            MODEL_FILE,
            monitor="val_accuracy",
            save_best_only=True
        )
    ]

    history = model.fit(
        X_train, y_train,
        validation_split=0.20,
        epochs=80,
        batch_size=32,
        callbacks=callbacks,
        verbose=1
    )

    # Test results.
    model = load_model(MODEL_FILE)
    probabilities = model.predict(X_test, verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    actual = np.argmax(y_test, axis=1)

    accuracy = accuracy_score(actual, predictions)
    print("\n======================================")
    print(f"TEST ACCURACY: {accuracy * 100:.2f}%")
    print("======================================\n")

    print(classification_report(
        actual,
        predictions,
        target_names=encoder.classes_,
        digits=4
    ))

    # Accuracy graph.
    plt.figure(figsize=(8, 5))
    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("BiLSTM Training and Validation Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("accuracy_graph.png", dpi=200)
    plt.show()

    # Loss graph.
    plt.figure(figsize=(8, 5))
    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("BiLSTM Training and Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("loss_graph.png", dpi=200)
    plt.show()

    # Confusion matrix.
    cm = confusion_matrix(actual, predictions)
    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        xticklabels=encoder.classes_,
        yticklabels=encoder.classes_
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Skating Type Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=200)
    plt.show()

    return model


# ---------------- TECHNIQUE FEEDBACK ----------------
def get_technique_feedback(sequence, predicted_label):
    """
    Provides heuristic coaching feedback from joint angles.
    IMPORTANT: These are starting rules, not biomechanically validated
    judging standards. For accurate coaching, create expert-labeled
    reference angle ranges for your skating style/camera setup.
    """
    angles = calculate_angles(sequence)
    feedback = []

    # Use middle frames to reduce noise.
    mid = slice(max(0, len(sequence)//3), min(len(sequence), 2*len(sequence)//3))

    lk = np.nanmedian(angles["left_knee"][mid])
    rk = np.nanmedian(angles["right_knee"][mid])
    le = np.nanmedian(angles["left_elbow"][mid])
    re = np.nanmedian(angles["right_elbow"][mid])
    lt = np.nanmedian(angles["shoulder_tilt"][mid])

    # Generic posture checks.
    if np.isfinite(lk) and np.isfinite(rk):
        if min(lk, rk) < 105:
            feedback.append("Knee angle is very closed: work on controlled knee extension.")
        elif max(lk, rk) > 175:
            feedback.append("Leg is very straight: maintain controlled knee flexion during preparation/landing.")

    if np.isfinite(le) and np.isfinite(re):
        if min(le, re) < 55:
            feedback.append("Arm angle is very closed: keep the upper body/arms controlled during rotation.")
        elif max(le, re) > 175:
            feedback.append("Arms are very open: work on consistent arm position through take-off and rotation.")

    if np.isfinite(lt) and abs(lt) > 15:
        feedback.append(
            f"Shoulder line is tilted about {abs(lt):.1f}°. "
            "Work on keeping the shoulders more stable through the jump."
        )

    # Skill-specific cues.
    cues = {
        "Axel": [
            "Check the forward take-off edge and maintain a strong take-off posture.",
            "Keep the free-leg/arm timing consistent during take-off and rotation.",
            "Focus on a controlled landing position with the landing knee absorbing impact."
        ],
        "Flip": [
            "Check the skating-leg inside-edge preparation.",
            "Keep toe-pick assistance and upper-body timing consistent.",
            "Avoid opening the shoulders too early during rotation."
        ],
        "Lutz": [
            "Check the long back outside-edge preparation.",
            "Maintain the counter-rotated upper body before toe-pick take-off.",
            "Avoid changing edge direction before take-off."
        ],
        "Salchow": [
            "Check the inside-edge preparation and free-leg swing.",
            "Coordinate hip/shoulder rotation with the take-off.",
            "Keep the landing stable and controlled."
        ],
        "Toe Loop": [
            "Check the toe-pick entry and skating-edge preparation.",
            "Keep the upper body controlled while initiating rotation.",
            "Work on consistent landing knee flexion."
        ]
    }

    feedback.extend(cues.get(predicted_label, []))

    if not feedback:
        feedback.append("No major heuristic angle issue detected. Compare your motion with an expert reference video.")

    return feedback, angles


# ---------------- VIDEO TESTING ----------------
def predict_video(video_path):
    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError(
            f"{MODEL_FILE} not found. Train the model first."
        )

    model = load_model(MODEL_FILE)
    encoder = joblib.load(LABEL_FILE)
    scaler = joblib.load(SCALER_FILE)

    sequence = read_video_sequence(video_path)
    if sequence is None:
        raise RuntimeError("Could not detect enough MediaPipe pose landmarks.")

    X = sequence[np.newaxis, :, :]
    X = (X - scaler["mean"]) / scaler["std"]

    probs = model.predict(X, verbose=0)[0]
    order = np.argsort(probs)[::-1]

    print("\n========== SKATING PREDICTION ==========")
    for i in order:
        print(f"{encoder.classes_[i]:10s}: {probs[i]*100:.2f}%")

    predicted = encoder.classes_[order[0]]
    confidence = probs[order[0]]

    print(f"\nDetected Skill: {predicted}")
    print(f"Confidence: {confidence*100:.2f}%")

    feedback, angles = get_technique_feedback(sequence, predicted)

    print("\n========== TECHNIQUE FEEDBACK ==========")
    for i, item in enumerate(feedback, 1):
        print(f"{i}. {item}")

    # Plot angle trends for visual analysis.
    plt.figure(figsize=(10, 6))
    for name, values in angles.items():
        plt.plot(values, label=name)
    plt.xlabel("Sequence Frame")
    plt.ylabel("Angle (degrees)")
    plt.title(f"Technique Angle Analysis - {predicted}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("test_angle_analysis.png", dpi=200)
    plt.show()

    return predicted, confidence, feedback


# ---------------- MAIN MENU ----------------
if __name__ == "__main__":
    print("""
===========================================
 SKATING DETECTION - MEDIAPIPE + BiLSTM
===========================================

1. Train using CSV
2. Extract REAL CSV from labeled videos
3. Test a new skating video
""")

    choice = input("Enter choice (1/2/3): ").strip()

    if choice == "1":
        train()

    elif choice == "2":
        extract_dataset_from_videos(
            VIDEO_DIR,
            "real_skating_dataset.csv"
        )

    elif choice == "3":
        video = input("Enter video path: ").strip()
        predict_video(video)

    else:
        print("Invalid choice.")
