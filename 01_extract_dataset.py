import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from pathlib import Path

VIDEO_DIR = "videos"
OUTPUT_CSV = "real_skating_dataset.csv"
SEQ_LEN = 30
N_FEATURES = 99
CLASSES = ["Axel", "Flip", "Lutz", "Salchow", "Toe Loop"]
mp_pose = mp.solutions.pose

def extract_landmarks(frame, pose):
    result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if not result.pose_landmarks:
        return None
    values = []
    for lm in result.pose_landmarks.landmark:
        values.extend([lm.x, lm.y, lm.z])
    return np.asarray(values, dtype=np.float32)

def normalize_sequence(sequence):
    seq = np.asarray(sequence).reshape(-1, 33, 3)
    out = seq.copy()
    for t in range(len(seq)):
        hip = (seq[t,23,:2] + seq[t,24,:2]) / 2
        shoulder = np.linalg.norm(seq[t,11,:2] - seq[t,12,:2])
        if shoulder < 1e-4: shoulder = 1.0
        out[t,:,:2] = (seq[t,:,:2] - hip) / shoulder
    return out.reshape(len(seq), N_FEATURES)

def process_video(video_path):
    frames = []
    with mp_pose.Pose(static_image_mode=False, model_complexity=1,
                      min_detection_confidence=0.5,
                      min_tracking_confidence=0.5) as pose:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print("Cannot open:", video_path)
            return None
        while True:
            ok, frame = cap.read()
            if not ok: break
            lm = extract_landmarks(frame, pose)
            if lm is not None: frames.append(lm)
        cap.release()
    if len(frames) < SEQ_LEN:
        print(f"Skipped {video_path}: only {len(frames)} valid pose frames.")
        return None
    idx = np.linspace(0, len(frames)-1, SEQ_LEN).astype(int)
    return normalize_sequence(np.asarray(frames)[idx])

def create_dataset():
    rows = []
    root = Path(VIDEO_DIR)
    for label in CLASSES:
        folder = root / label
        if not folder.exists():
            print("Missing folder:", folder)
            continue
        videos = []
        for ext in ["*.mp4","*.avi","*.mov","*.mkv"]:
            videos.extend(folder.glob(ext))
        print(f"\n{label}: {len(videos)} videos")
        for video in videos:
            print("Processing:", video)
            seq = process_video(video)
            if seq is None: continue
            sid = f"{label}_{video.stem}"
            for frame_no in range(SEQ_LEN):
                row = {"sequence_id": sid, "frame": frame_no, "label": label}
                for f in range(N_FEATURES):
                    lm, axis = f//3, ["x","y","z"][f%3]
                    row[f"lm{lm}_{axis}"] = float(seq[frame_no,f])
                rows.append(row)
    if not rows:
        raise RuntimeError("No data extracted. Check the videos/ folders.")
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False)
    print("\nExtraction complete:", OUTPUT_CSV)
    print("Shape:", df.shape)
    print(df.groupby("label")["sequence_id"].nunique())

if __name__ == "__main__":
    create_dataset()
