import os
import cv2
import joblib
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_FILE = "skating_bilstm.keras"
LABEL_FILE = "skating_label_encoder.pkl"
SCALER_FILE = "skating_scaler.pkl"

SEQ_LEN = 30
N_FEATURES = 99

OUTPUT_VIDEO = "skating_result.mp4"

# MediaPipe
mp_pose = mp.solutions.pose


# ============================================================
# COLORS - OpenCV uses BGR
# ============================================================

GREEN = (0, 255, 0)
RED = (0, 0, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
YELLOW = (0, 255, 255)
CYAN = (255, 255, 0)


# ============================================================
# SAFE FLOAT CONVERSION
# ============================================================

def safe_float(value):
    try:
        return float(np.asarray(value).squeeze())
    except Exception:
        return float("nan")


# ============================================================
# CALCULATE ANGLE
# ============================================================

def calculate_angle(a, b, c):

    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    c = np.asarray(c, dtype=np.float32)

    ba = a - b
    bc = c - b

    denominator = (
        np.linalg.norm(ba) *
        np.linalg.norm(bc)
    )

    if denominator < 1e-8:
        return float("nan")

    cosine_value = np.dot(ba, bc) / denominator

    cosine_value = np.clip(
        cosine_value,
        -1.0,
        1.0
    )

    angle = np.degrees(
        np.arccos(cosine_value)
    )

    return safe_float(angle)


# ============================================================
# GET BODY ANGLES
# ============================================================

def get_angles(points):

    points = np.asarray(points)

    angles = {}

    # --------------------------------------------------------
    # LEFT KNEE
    # Hip -> Knee -> Ankle
    # --------------------------------------------------------

    angles["left_knee"] = calculate_angle(
        points[23],
        points[25],
        points[27]
    )

    # --------------------------------------------------------
    # RIGHT KNEE
    # --------------------------------------------------------

    angles["right_knee"] = calculate_angle(
        points[24],
        points[26],
        points[28]
    )

    # --------------------------------------------------------
    # LEFT ELBOW
    # Shoulder -> Elbow -> Wrist
    # --------------------------------------------------------

    angles["left_elbow"] = calculate_angle(
        points[11],
        points[13],
        points[15]
    )

    # --------------------------------------------------------
    # RIGHT ELBOW
    # --------------------------------------------------------

    angles["right_elbow"] = calculate_angle(
        points[12],
        points[14],
        points[16]
    )

    # --------------------------------------------------------
    # LEFT HIP
    # Shoulder -> Hip -> Knee
    # --------------------------------------------------------

    angles["left_hip"] = calculate_angle(
        points[11],
        points[23],
        points[25]
    )

    # --------------------------------------------------------
    # RIGHT HIP
    # --------------------------------------------------------

    angles["right_hip"] = calculate_angle(
        points[12],
        points[24],
        points[26]
    )

    # --------------------------------------------------------
    # SHOULDER TILT
    # --------------------------------------------------------

    shoulder_vector = (
        points[12, :2] -
        points[11, :2]
    )

    shoulder_tilt = np.degrees(
        np.arctan2(
            shoulder_vector[1],
            shoulder_vector[0]
        )
    )

    angles["shoulder_tilt"] = abs(
        safe_float(shoulder_tilt)
    )

    return angles


# ============================================================
# NORMALIZE SEQUENCE
# ============================================================

def normalize_sequence(sequence):

    sequence = np.asarray(
        sequence,
        dtype=np.float32
    )

    sequence = sequence.reshape(
        -1,
        33,
        3
    )

    output = sequence.copy()

    for t in range(len(sequence)):

        # ----------------------------------------------------
        # Hip center
        # ----------------------------------------------------

        hip_center = (
            sequence[t, 23, :2] +
            sequence[t, 24, :2]
        ) / 2.0

        # ----------------------------------------------------
        # Shoulder width
        # ----------------------------------------------------

        shoulder_width = np.linalg.norm(
            sequence[t, 11, :2] -
            sequence[t, 12, :2]
        )

        if shoulder_width < 1e-4:
            shoulder_width = 1.0

        # ----------------------------------------------------
        # Normalize X/Y
        # ----------------------------------------------------

        output[
            t,
            :,
            :2
        ] = (
            sequence[t, :, :2] -
            hip_center
        ) / shoulder_width

    return output.reshape(
        len(sequence),
        N_FEATURES
    )


# ============================================================
# PROCESS FRAME
# ============================================================

def process_frame(frame, pose):

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    result = pose.process(rgb)

    return result


# ============================================================
# CHECK INDIVIDUAL ANGLES
#
# IMPORTANT:
# Every angle has its own status.
# This prevents unrelated joints becoming red.
# ============================================================

def check_positions(points, skating_type):

    angles = get_angles(points)

    angle_status = {}

    # ========================================================
    # DEFAULT
    # ========================================================

    for key in angles:
        angle_status[key] = True

    # ========================================================
    # LEFT KNEE
    # Acceptable range: 105 - 175
    # ========================================================

    left_knee = angles["left_knee"]

    if np.isfinite(left_knee):

        if left_knee < 105 or left_knee > 175:
            angle_status["left_knee"] = False

    else:
        angle_status["left_knee"] = False

    # ========================================================
    # RIGHT KNEE
    # ========================================================

    right_knee = angles["right_knee"]

    if np.isfinite(right_knee):

        if right_knee < 105 or right_knee > 175:
            angle_status["right_knee"] = False

    else:
        angle_status["right_knee"] = False

    # ========================================================
    # LEFT ELBOW
    # Acceptable range: 55 - 175
    # ========================================================

    left_elbow = angles["left_elbow"]

    if np.isfinite(left_elbow):

        if left_elbow < 55 or left_elbow > 175:
            angle_status["left_elbow"] = False

    else:
        angle_status["left_elbow"] = False

    # ========================================================
    # RIGHT ELBOW
    # ========================================================

    right_elbow = angles["right_elbow"]

    if np.isfinite(right_elbow):

        if right_elbow < 55 or right_elbow > 175:
            angle_status["right_elbow"] = False

    else:
        angle_status["right_elbow"] = False

    # ========================================================
    # LEFT HIP
    # ========================================================

    left_hip = angles["left_hip"]

    if np.isfinite(left_hip):

        if left_hip < 45:
            angle_status["left_hip"] = False

    else:
        angle_status["left_hip"] = False

    # ========================================================
    # RIGHT HIP
    # ========================================================

    right_hip = angles["right_hip"]

    if np.isfinite(right_hip):

        if right_hip < 45:
            angle_status["right_hip"] = False

    else:
        angle_status["right_hip"] = False

    # ========================================================
    # SHOULDER
    # ========================================================

    shoulder = angles["shoulder_tilt"]

    if np.isfinite(shoulder):

        if shoulder > 15:
            angle_status["shoulder_tilt"] = False

    else:
        angle_status["shoulder_tilt"] = False

    # ========================================================
    # SKATING-SPECIFIC CHECKS
    # ========================================================

    if skating_type == "Axel":

        # Landing/body control
        if (
            np.isfinite(left_knee)
            and left_knee > 175
        ):
            angle_status["left_knee"] = False

        if (
            np.isfinite(right_knee)
            and right_knee > 175
        ):
            angle_status["right_knee"] = False

    elif skating_type == "Flip":

        # Excessive knee closure
        if (
            np.isfinite(left_knee)
            and left_knee < 95
        ):
            angle_status["left_knee"] = False

        if (
            np.isfinite(right_knee)
            and right_knee < 95
        ):
            angle_status["right_knee"] = False

    elif skating_type == "Lutz":

        # Shoulder control
        if (
            np.isfinite(shoulder)
            and shoulder > 15
        ):
            angle_status["shoulder_tilt"] = False

    elif skating_type == "Salchow":

        # Hip/free-leg control
        if (
            np.isfinite(left_hip)
            and left_hip < 45
        ):
            angle_status["left_hip"] = False

        if (
            np.isfinite(right_hip)
            and right_hip < 45
        ):
            angle_status["right_hip"] = False

    elif skating_type == "Toe Loop":

        # Lower body control
        if (
            np.isfinite(left_knee)
            and left_knee < 95
        ):
            angle_status["left_knee"] = False

        if (
            np.isfinite(right_knee)
            and right_knee < 95
        ):
            angle_status["right_knee"] = False

    # ========================================================
    # OVERALL STATUS
    # ========================================================

    overall_good = all(
        angle_status.values()
    )

    return (
        angle_status,
        angles,
        overall_good
    )


# ============================================================
# ANGLE CONNECTIONS
#
# Each angle gets its own three-joint connection.
# ============================================================

ANGLE_CONNECTIONS = {

    "left_knee": (23, 25, 27),

    "right_knee": (24, 26, 28),

    "left_elbow": (11, 13, 15),

    "right_elbow": (12, 14, 16),

    "left_hip": (11, 23, 25),

    "right_hip": (12, 24, 26),

}


# ============================================================
# DRAW ANGLE ARC / LABEL
# ============================================================

def draw_angle_label(
    frame,
    pose_landmarks,
    angle_name,
    angle_value,
    is_good
):

    if pose_landmarks is None:
        return

    if not np.isfinite(angle_value):
        return

    height, width = frame.shape[:2]

    connection = ANGLE_CONNECTIONS.get(
        angle_name
    )

    if connection is None:
        return

    a_index, b_index, c_index = connection

    a = pose_landmarks.landmark[a_index]
    b = pose_landmarks.landmark[b_index]
    c = pose_landmarks.landmark[c_index]

    ax = int(a.x * width)
    ay = int(a.y * height)

    bx = int(b.x * width)
    by = int(b.y * height)

    cx = int(c.x * width)
    cy = int(c.y * height)

    color = GREEN if is_good else RED

    # --------------------------------------------------------
    # Draw the two arms of the angle
    # --------------------------------------------------------

    cv2.line(
        frame,
        (bx, by),
        (ax, ay),
        color,
        4
    )

    cv2.line(
        frame,
        (bx, by),
        (cx, cy),
        color,
        4
    )

    # --------------------------------------------------------
    # Draw angle point
    # --------------------------------------------------------

    cv2.circle(
        frame,
        (bx, by),
        10,
        color,
        -1
    )

    cv2.circle(
        frame,
        (bx, by),
        12,
        WHITE,
        2
    )

    # --------------------------------------------------------
    # Label position
    # --------------------------------------------------------

    label_x = bx + 12
    label_y = by - 12

    # Keep text inside screen
    label_x = max(
        5,
        min(label_x, width - 180)
    )

    label_y = max(
        25,
        min(label_y, height - 10)
    )

    if "knee" in angle_name:
        label = (
            f"{angle_name.replace('_', ' ').title()}: "
            f"{angle_value:.0f}°"
        )

    elif "elbow" in angle_name:
        label = (
            f"{angle_name.replace('_', ' ').title()}: "
            f"{angle_value:.0f}°"
        )

    elif "hip" in angle_name:
        label = (
            f"{angle_name.replace('_', ' ').title()}: "
            f"{angle_value:.0f}°"
        )

    else:
        label = (
            f"Shoulder Tilt: "
            f"{angle_value:.0f}°"
        )

    # Background box
    (text_width, text_height), baseline = cv2.getTextSize(
        label,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        2
    )

    cv2.rectangle(
        frame,
        (
            label_x - 4,
            label_y - text_height - 5
        ),
        (
            label_x + text_width + 4,
            label_y + baseline + 4
        ),
        BLACK,
        -1
    )

    cv2.putText(
        frame,
        label,
        (label_x, label_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        color,
        2,
        cv2.LINE_AA
    )


# ============================================================
# DRAW MEDIAPIPE LANDMARKS
#
# Normal MediaPipe skeleton = GREEN
# Wrong angle skeleton = RED only around that angle
# ============================================================

def draw_landmarks(
    frame,
    pose_landmarks,
    angle_status
):

    if pose_landmarks is None:
        return frame

    height, width = frame.shape[:2]

    # ========================================================
    # First draw complete MediaPipe skeleton in GREEN
    # ========================================================

    for connection in mp_pose.POSE_CONNECTIONS:

        start_index = connection[0]
        end_index = connection[1]

        start = pose_landmarks.landmark[
            start_index
        ]

        end = pose_landmarks.landmark[
            end_index
        ]

        x1 = int(start.x * width)
        y1 = int(start.y * height)

        x2 = int(end.x * width)
        y2 = int(end.y * height)

        # Default GREEN
        cv2.line(
            frame,
            (x1, y1),
            (x2, y2),
            GREEN,
            3
        )

    # ========================================================
    # Now overlay RED only on wrong angle connections
    # ========================================================

    for angle_name, is_good in angle_status.items():

        if is_good:
            continue

        connection = ANGLE_CONNECTIONS.get(
            angle_name
        )

        if connection is None:
            continue

        a_index, b_index, c_index = connection

        a = pose_landmarks.landmark[a_index]
        b = pose_landmarks.landmark[b_index]
        c = pose_landmarks.landmark[c_index]

        ax = int(a.x * width)
        ay = int(a.y * height)

        bx = int(b.x * width)
        by = int(b.y * height)

        cx = int(c.x * width)
        cy = int(c.y * height)

        # Red wrong-angle lines
        cv2.line(
            frame,
            (ax, ay),
            (bx, by),
            RED,
            5
        )

        cv2.line(
            frame,
            (bx, by),
            (cx, cy),
            RED,
            5
        )

    # ========================================================
    # Draw ALL 33 landmarks
    #
    # Only landmarks belonging to a wrong angle become RED.
    # Everything else stays GREEN.
    # ========================================================

    wrong_landmarks = set()

    for angle_name, is_good in angle_status.items():

        if not is_good:

            connection = ANGLE_CONNECTIONS.get(
                angle_name
            )

            if connection:

                for index in connection:
                    wrong_landmarks.add(index)

    # ========================================================
    # Landmark drawing
    # ========================================================

    for index, landmark in enumerate(
        pose_landmarks.landmark
    ):

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        if index in wrong_landmarks:

            color = RED

        else:

            color = GREEN

        # Outer circle
        cv2.circle(
            frame,
            (x, y),
            7,
            color,
            -1
        )

        # White border
        cv2.circle(
            frame,
            (x, y),
            9,
            WHITE,
            1
        )

    return frame


# ============================================================
# DRAW SHOULDER TILT
# ============================================================

def draw_shoulder_angle(
    frame,
    pose_landmarks,
    angle_value,
    is_good
):

    if pose_landmarks is None:
        return

    if not np.isfinite(angle_value):
        return

    height, width = frame.shape[:2]

    left = pose_landmarks.landmark[11]
    right = pose_landmarks.landmark[12]

    x1 = int(left.x * width)
    y1 = int(left.y * height)

    x2 = int(right.x * width)
    y2 = int(right.y * height)

    color = GREEN if is_good else RED

    # Shoulder line
    cv2.line(
        frame,
        (x1, y1),
        (x2, y2),
        color,
        5
    )

    # Label
    center_x = int(
        (x1 + x2) / 2
    )

    center_y = int(
        (y1 + y2) / 2
    )

    label = (
        f"Shoulder Tilt: "
        f"{angle_value:.0f}°"
    )

    cv2.putText(
        frame,
        label,
        (
            max(5, center_x - 70),
            max(25, center_y - 15)
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        color,
        2,
        cv2.LINE_AA
    )


# ============================================================
# GENERATE FRAME FEEDBACK
# ============================================================

def generate_frame_feedback(
    angles,
    angle_status
):

    feedback = []

    # --------------------------------------------------------
    # LEFT KNEE
    # --------------------------------------------------------

    if not angle_status["left_knee"]:

        value = angles["left_knee"]

        if np.isfinite(value):

            if value < 105:
                feedback.append(
                    f"LEFT KNEE LOW ({value:.0f}°)"
                )

            elif value > 175:
                feedback.append(
                    f"LEFT KNEE TOO STRAIGHT ({value:.0f}°)"
                )

    # --------------------------------------------------------
    # RIGHT KNEE
    # --------------------------------------------------------

    if not angle_status["right_knee"]:

        value = angles["right_knee"]

        if np.isfinite(value):

            if value < 105:
                feedback.append(
                    f"RIGHT KNEE LOW ({value:.0f}°)"
                )

            elif value > 175:
                feedback.append(
                    f"RIGHT KNEE TOO STRAIGHT ({value:.0f}°)"
                )

    # --------------------------------------------------------
    # LEFT ELBOW
    # --------------------------------------------------------

    if not angle_status["left_elbow"]:

        value = angles["left_elbow"]

        if np.isfinite(value):

            if value < 55:
                feedback.append(
                    f"LEFT ARM TOO CLOSED ({value:.0f}°)"
                )

            elif value > 175:
                feedback.append(
                    f"LEFT ARM TOO OPEN ({value:.0f}°)"
                )

    # --------------------------------------------------------
    # RIGHT ELBOW
    # --------------------------------------------------------

    if not angle_status["right_elbow"]:

        value = angles["right_elbow"]

        if np.isfinite(value):

            if value < 55:
                feedback.append(
                    f"RIGHT ARM TOO CLOSED ({value:.0f}°)"
                )

            elif value > 175:
                feedback.append(
                    f"RIGHT ARM TOO OPEN ({value:.0f}°)"
                )

    # --------------------------------------------------------
    # LEFT HIP
    # --------------------------------------------------------

    if not angle_status["left_hip"]:

        value = angles["left_hip"]

        if np.isfinite(value):

            feedback.append(
                f"LEFT HIP ANGLE LOW ({value:.0f}°)"
            )

    # --------------------------------------------------------
    # RIGHT HIP
    # --------------------------------------------------------

    if not angle_status["right_hip"]:

        value = angles["right_hip"]

        if np.isfinite(value):

            feedback.append(
                f"RIGHT HIP ANGLE LOW ({value:.0f}°)"
            )

    # --------------------------------------------------------
    # SHOULDER
    # --------------------------------------------------------

    if not angle_status["shoulder_tilt"]:

        value = angles["shoulder_tilt"]

        if np.isfinite(value):

            feedback.append(
                f"SHOULDER TILT HIGH ({value:.0f}°)"
            )

    return feedback


# ============================================================
# LOAD SAVED MODEL
# ============================================================

def load_saved_model():

    required_files = [
        MODEL_FILE,
        LABEL_FILE,
        SCALER_FILE
    ]

    for file in required_files:

        if not os.path.exists(file):

            raise FileNotFoundError(
                f"\nMissing file: {file}\n"
                "Please run 02_train_bilstm.py first."
            )

    print("\nLoading trained BiLSTM model...")

    model = load_model(
        MODEL_FILE
    )

    encoder = joblib.load(
        LABEL_FILE
    )

    scaler = joblib.load(
        SCALER_FILE
    )

    print("Model loaded successfully.")

    return (
        model,
        encoder,
        scaler
    )


# ============================================================
# EXTRACT VIDEO POSE DATA
# ============================================================

def extract_video_data(video_path):

    cap = cv2.VideoCapture(
        video_path
    )

    if not cap.isOpened():

        raise RuntimeError(
            "Could not open video:\n"
            + video_path
        )

    frames = []
    pose_results = []
    pose_data = []

    print(
        "\nExtracting MediaPipe landmarks..."
    )

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            result = process_frame(
                frame,
                pose
            )

            frames.append(
                frame
            )

            pose_results.append(
                result
            )

            if result.pose_landmarks:

                values = []

                for landmark in (
                    result.pose_landmarks.landmark
                ):

                    values.extend([
                        landmark.x,
                        landmark.y,
                        landmark.z
                    ])

                pose_data.append(
                    values
                )

    cap.release()

    if len(frames) == 0:

        raise RuntimeError(
            "No frames found in video."
        )

    if len(pose_data) < SEQ_LEN:

        raise RuntimeError(
            f"Only {len(pose_data)} frames "
            "with detected pose were found.\n"
            f"At least {SEQ_LEN} pose frames "
            "are required."
        )

    print(
        f"Total video frames: {len(frames)}"
    )

    print(
        f"Pose frames detected: {len(pose_data)}"
    )

    return (
        frames,
        pose_results,
        pose_data
    )


# ============================================================
# PREDICTION
# ============================================================

def predict_skating_type(
    pose_data,
    model,
    encoder,
    scaler
):

    pose_data = np.asarray(
        pose_data,
        dtype=np.float32
    )

    # --------------------------------------------------------
    # Select 30 equally spaced pose frames
    # --------------------------------------------------------

    indexes = np.linspace(
        0,
        len(pose_data) - 1,
        SEQ_LEN
    ).astype(int)

    selected = pose_data[
        indexes
    ]

    # --------------------------------------------------------
    # Normalize
    # --------------------------------------------------------

    sequence = normalize_sequence(
        selected
    )

    # --------------------------------------------------------
    # Reshape for model
    # --------------------------------------------------------

    X = sequence[
        np.newaxis,
        :,
        :
    ]

    # --------------------------------------------------------
    # Apply saved scaler
    # --------------------------------------------------------

    X = (
        X - scaler["mean"]
    ) / scaler["std"]

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    probabilities = model.predict(
        X,
        verbose=0
    )[0]

    # --------------------------------------------------------
    # Sort probabilities
    # --------------------------------------------------------

    sorted_indexes = np.argsort(
        probabilities
    )[::-1]

    predicted_index = sorted_indexes[0]

    predicted_label = encoder.classes_[
        predicted_index
    ]

    confidence = probabilities[
        predicted_index
    ]

    return (
        predicted_label,
        confidence,
        probabilities,
        sequence
    )


# ============================================================
# DRAW TOP INFORMATION PANEL
# ============================================================

def draw_top_panel(
    frame,
    predicted_label,
    confidence,
    overall_good
):

    # Panel
    cv2.rectangle(
        frame,
        (5, 5),
        (570, 125),
        BLACK,
        -1
    )

    # --------------------------------------------------------
    # Skating type
    # --------------------------------------------------------

    cv2.putText(
        frame,
        f"SKATING TYPE: {predicted_label}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        WHITE,
        2,
        cv2.LINE_AA
    )

    # --------------------------------------------------------
    # Confidence
    # --------------------------------------------------------

    cv2.putText(
        frame,
        f"CONFIDENCE: {confidence * 100:.1f}%",
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        WHITE,
        2,
        cv2.LINE_AA
    )

    # --------------------------------------------------------
    # Overall status
    # --------------------------------------------------------

    if overall_good:

        status_text = "POSE: CORRECT"
        status_color = GREEN

    else:

        status_text = "POSE: IMPROVE"
        status_color = RED

    cv2.putText(
        frame,
        status_text,
        (20, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        status_color,
        2,
        cv2.LINE_AA
    )

    # --------------------------------------------------------
    # Legend
    # --------------------------------------------------------

    cv2.circle(
        frame,
        (365, 96),
        7,
        GREEN,
        -1
    )

    cv2.putText(
        frame,
        "GOOD",
        (380, 101),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        GREEN,
        1,
        cv2.LINE_AA
    )

    cv2.circle(
        frame,
        (450, 96),
        7,
        RED,
        -1
    )

    cv2.putText(
        frame,
        "WRONG",
        (465, 101),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        RED,
        1,
        cv2.LINE_AA
    )


# ============================================================
# DRAW ANGLE INFORMATION PANEL
# ============================================================

def draw_angle_panel(
    frame,
    angles,
    angle_status
):

    height, width = frame.shape[:2]

    panel_x1 = width - 280
    panel_x2 = width - 5

    panel_y1 = 135
    panel_y2 = 390

    # Background
    cv2.rectangle(
        frame,
        (panel_x1, panel_y1),
        (panel_x2, panel_y2),
        BLACK,
        -1
    )

    cv2.putText(
        frame,
        "ANGLE ANALYSIS",
        (panel_x1 + 10, panel_y1 + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        WHITE,
        2,
        cv2.LINE_AA
    )

    angle_items = [
        ("L Knee", "left_knee"),
        ("R Knee", "right_knee"),
        ("L Elbow", "left_elbow"),
        ("R Elbow", "right_elbow"),
        ("L Hip", "left_hip"),
        ("R Hip", "right_hip"),
        ("Shoulder", "shoulder_tilt")
    ]

    y = panel_y1 + 52

    for display_name, key in angle_items:

        value = safe_float(
            angles[key]
        )

        good = angle_status[key]

        color = GREEN if good else RED

        if np.isfinite(value):

            text = (
                f"{display_name}: "
                f"{value:.0f} deg"
            )

        else:

            text = (
                f"{display_name}: N/A"
            )

        cv2.putText(
            frame,
            text,
            (panel_x1 + 10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            2,
            cv2.LINE_AA
        )

        y += 30


# ============================================================
# DRAW FEEDBACK PANEL
# ============================================================

def draw_feedback_panel(
    frame,
    feedback
):

    height, width = frame.shape[:2]

    if not feedback:
        return

    panel_height = min(
        40 + len(feedback) * 28,
        200
    )

    x1 = 5
    y1 = 135
    x2 = min(
        430,
        width - 5
    )
    y2 = y1 + panel_height

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        BLACK,
        -1
    )

    cv2.putText(
        frame,
        "CORRECTION",
        (x1 + 10, y1 + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        RED,
        2,
        cv2.LINE_AA
    )

    y = y1 + 52

    for item in feedback:

        cv2.putText(
            frame,
            item,
            (x1 + 10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            RED,
            1,
            cv2.LINE_AA
        )

        y += 26


# ============================================================
# PLAY VIDEO WITH LIVE LANDMARKS
# ============================================================

def play_video_with_landmarks(
    frames,
    pose_results,
    predicted_label,
    confidence,
    fps,
    width,
    height
):

    print("\n==========================================")
    print("PLAYING ANALYZED VIDEO")
    print("==========================================")

    print(
        "GREEN = CORRECT / ACCEPTABLE"
    )

    print(
        "RED = WRONG ANGLE / NEEDS IMPROVEMENT"
    )

    print(
        "Press Q to stop."
    )

    # ========================================================
    # OUTPUT VIDEO
    # ========================================================

    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    writer = cv2.VideoWriter(
        OUTPUT_VIDEO,
        fourcc,
        fps,
        (width, height)
    )

    # ========================================================
    # PROCESS EVERY VIDEO FRAME
    # ========================================================

    for frame_number in range(
        len(frames)
    ):

        frame = frames[
            frame_number
        ].copy()

        result = pose_results[
            frame_number
        ]

        # ====================================================
        # POSE DETECTED
        # ====================================================

        if result.pose_landmarks:

            points = np.array([
                [
                    lm.x,
                    lm.y,
                    lm.z
                ]
                for lm in (
                    result.pose_landmarks.landmark
                )
            ])

            # ------------------------------------------------
            # Check every angle
            # ------------------------------------------------

            (
                angle_status,
                angles,
                overall_good
            ) = check_positions(
                points,
                predicted_label
            )

            # ------------------------------------------------
            # Draw green/red landmarks
            # ------------------------------------------------

            frame = draw_landmarks(
                frame,
                result.pose_landmarks,
                angle_status
            )

            # ------------------------------------------------
            # Draw angle-specific lines and labels
            # ------------------------------------------------

            for angle_name in [
                "left_knee",
                "right_knee",
                "left_elbow",
                "right_elbow",
                "left_hip",
                "right_hip"
            ]:

                draw_angle_label(
                    frame,
                    result.pose_landmarks,
                    angle_name,
                    angles[angle_name],
                    angle_status[angle_name]
                )

            # ------------------------------------------------
            # Shoulder
            # ------------------------------------------------

            draw_shoulder_angle(
                frame,
                result.pose_landmarks,
                angles["shoulder_tilt"],
                angle_status["shoulder_tilt"]
            )

            # ------------------------------------------------
            # Top panel
            # ------------------------------------------------

            draw_top_panel(
                frame,
                predicted_label,
                confidence,
                overall_good
            )

            # ------------------------------------------------
            # Angle panel
            # ------------------------------------------------

            draw_angle_panel(
                frame,
                angles,
                angle_status
            )

            # ------------------------------------------------
            # Feedback
            # ------------------------------------------------

            feedback = generate_frame_feedback(
                angles,
                angle_status
            )

            draw_feedback_panel(
                frame,
                feedback
            )

        # ====================================================
        # POSE NOT DETECTED
        # ====================================================

        else:

            cv2.rectangle(
                frame,
                (5, 5),
                (570, 100),
                BLACK,
                -1
            )

            cv2.putText(
                frame,
                "POSE NOT DETECTED",
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                RED,
                2,
                cv2.LINE_AA
            )

            cv2.putText(
                frame,
                f"Detected Skill: {predicted_label}",
                (20, 78),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                WHITE,
                2,
                cv2.LINE_AA
            )

        # ====================================================
        # FRAME NUMBER
        # ====================================================

        cv2.putText(
            frame,
            f"Frame: {frame_number + 1}/{len(frames)}",
            (20, height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            WHITE,
            2,
            cv2.LINE_AA
        )

        # ====================================================
        # WRITE VIDEO
        # ====================================================

        writer.write(
            frame
        )

        # ====================================================
        # SHOW VIDEO
        # ====================================================

        cv2.imshow(
            "Skating Prediction - MediaPipe + BiLSTM",
            frame
        )

        delay = max(
            1,
            int(1000 / fps)
        )

        key = cv2.waitKey(
            delay
        ) & 0xFF

        if key == ord("q"):
            break

    writer.release()

    cv2.destroyAllWindows()


# ============================================================
# FINAL REPORT
# ============================================================

def print_final_report(
    predicted_label,
    confidence,
    probabilities,
    encoder
):

    print("\n")
    print("=" * 60)
    print("             FINAL SKATING RESULT")
    print("=" * 60)

    print(
        f"Detected Skating Type : {predicted_label}"
    )

    print(
        f"Confidence            : "
        f"{confidence * 100:.2f}%"
    )

    print("\nClass Probabilities:")

    order = np.argsort(
        probabilities
    )[::-1]

    for index in order:

        print(
            f"  {encoder.classes_[index]:10s} : "
            f"{probabilities[index] * 100:.2f}%"
        )

    print("\n")
    print("=" * 60)

    print(
        "ANGLE VISUALIZATION"
    )

    print("=" * 60)

    print(
        "GREEN = Correct / acceptable angle"
    )

    print(
        "RED   = Incorrect angle"
    )

    print(
        "\nThe red marking is applied only to "
        "the joints forming the incorrect angle."
    )

    print(
        "\nNote: The angle thresholds are prototype "
        "technique thresholds and are not an official "
        "figure-skating judging system."
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 60)
    print("      SKATING TYPE DETECTION SYSTEM")
    print("      MediaPipe + BiLSTM + OpenCV")
    print("=" * 60)

    # ========================================================
    # INPUT VIDEO
    # ========================================================

    video_path = input(
        "\nEnter full path of skating video: "
    ).strip()

    # Remove quotes
    video_path = (
        video_path
        .strip('"')
        .strip("'")
    )

    if not video_path:

        print(
            "\nERROR: No video path entered."
        )

        print(
            r'Example: C:\Users\LENOVO\Desktop\skating\test.mp4'
        )

        return

    if not os.path.isfile(
        video_path
    ):

        print(
            "\nERROR: Video file does not exist."
        )

        print(
            "Path:"
        )

        print(
            video_path
        )

        return

    # ========================================================
    # LOAD MODEL
    # ========================================================

    try:

        (
            model,
            encoder,
            scaler
        ) = load_saved_model()

    except Exception as e:

        print(
            "\nERROR loading model:"
        )

        print(e)

        return

    # ========================================================
    # EXTRACT VIDEO DATA
    # ========================================================

    try:

        (
            frames,
            pose_results,
            pose_data
        ) = extract_video_data(
            video_path
        )

    except Exception as e:

        print(
            "\nERROR processing video:"
        )

        print(e)

        return

    # ========================================================
    # VIDEO PROPERTIES
    # ========================================================

    temp_cap = cv2.VideoCapture(
        video_path
    )

    fps = temp_cap.get(
        cv2.CAP_PROP_FPS
    )

    width = int(
        temp_cap.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    height = int(
        temp_cap.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    temp_cap.release()

    if fps <= 0:
        fps = 30

    # ========================================================
    # PREDICTION
    # ========================================================

    print(
        "\nRunning BiLSTM prediction..."
    )

    try:

        (
            predicted_label,
            confidence,
            probabilities,
            sequence
        ) = predict_skating_type(
            pose_data,
            model,
            encoder,
            scaler
        )

    except Exception as e:

        print(
            "\nERROR during prediction:"
        )

        print(e)

        return

    # ========================================================
    # FINAL RESULT
    # ========================================================

    print_final_report(
        predicted_label,
        confidence,
        probabilities,
        encoder
    )

    # ========================================================
    # PLAY + ANNOTATE VIDEO
    # ========================================================

    play_video_with_landmarks(
        frames,
        pose_results,
        predicted_label,
        confidence,
        fps,
        width,
        height
    )

    # ========================================================
    # COMPLETED
    # ========================================================

    print("\n")
    print("=" * 60)
    print("PROCESS COMPLETED")
    print("=" * 60)

    print(
        f"\nDetected Skill : {predicted_label}"
    )

    print(
        f"Confidence     : {confidence * 100:.2f}%"
    )

    print(
        f"\nAnnotated video saved as:"
    )

    print(
        os.path.abspath(
            OUTPUT_VIDEO
        )
    )

    print(
        "\nNo graphs were generated."
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()
