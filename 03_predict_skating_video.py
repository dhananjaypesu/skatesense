import os
import cv2
import joblib
import numpy as np
import mediapipe as mp
import matplotlib.pyplot as plt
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
OUTPUT_GRAPH = "test_angle_analysis.png"

mp_pose = mp.solutions.pose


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

    cosine_value = np.dot(
        ba,
        bc
    ) / denominator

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
# GET ANGLES
# ============================================================

def get_angles(points):

    points = np.asarray(points)

    angles = {}

    # Left knee
    angles["left_knee"] = calculate_angle(
        points[23],
        points[25],
        points[27]
    )

    # Right knee
    angles["right_knee"] = calculate_angle(
        points[24],
        points[26],
        points[28]
    )

    # Left elbow
    angles["left_elbow"] = calculate_angle(
        points[11],
        points[13],
        points[15]
    )

    # Right elbow
    angles["right_elbow"] = calculate_angle(
        points[12],
        points[14],
        points[16]
    )

    # Left hip
    angles["left_hip"] = calculate_angle(
        points[11],
        points[23],
        points[25]
    )

    # Right hip
    angles["right_hip"] = calculate_angle(
        points[12],
        points[24],
        points[26]
    )

    # Shoulder tilt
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

    for t in range(
        len(sequence)
    ):

        # Hip center
        hip_center = (
            sequence[t, 23, :2] +
            sequence[t, 24, :2]
        ) / 2.0

        # Shoulder width
        shoulder_width = np.linalg.norm(
            sequence[t, 11, :2] -
            sequence[t, 12, :2]
        )

        if shoulder_width < 1e-4:

            shoulder_width = 1.0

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
# MEDIAPIPE POSE
# ============================================================

def process_frame(
    frame,
    pose
):

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    result = pose.process(
        rgb
    )

    return result


# ============================================================
# CHECK BODY POSITIONS
# ============================================================

def check_positions(
    points,
    skating_type
):

    angles = get_angles(
        points
    )

    status = {}

    # Initially all landmarks are GREEN
    for i in range(33):

        status[i] = True

    # --------------------------------------------------------
    # KNEE CHECK
    # --------------------------------------------------------

    left_knee = angles[
        "left_knee"
    ]

    right_knee = angles[
        "right_knee"
    ]

    # Left knee
    if np.isfinite(left_knee):

        if (
            left_knee < 105
            or
            left_knee > 175
        ):

            status[23] = False
            status[25] = False
            status[27] = False

    # Right knee
    if np.isfinite(right_knee):

        if (
            right_knee < 105
            or
            right_knee > 175
        ):

            status[24] = False
            status[26] = False
            status[28] = False

    # --------------------------------------------------------
    # ELBOW CHECK
    # --------------------------------------------------------

    left_elbow = angles[
        "left_elbow"
    ]

    right_elbow = angles[
        "right_elbow"
    ]

    if np.isfinite(left_elbow):

        if (
            left_elbow < 55
            or
            left_elbow > 175
        ):

            status[11] = False
            status[13] = False
            status[15] = False

    if np.isfinite(right_elbow):

        if (
            right_elbow < 55
            or
            right_elbow > 175
        ):

            status[12] = False
            status[14] = False
            status[16] = False

    # --------------------------------------------------------
    # SHOULDER CHECK
    # --------------------------------------------------------

    shoulder = angles[
        "shoulder_tilt"
    ]

    if np.isfinite(shoulder):

        if shoulder > 15:

            status[11] = False
            status[12] = False

    # --------------------------------------------------------
    # SKATING TYPE SPECIFIC CHECKS
    # --------------------------------------------------------

    if skating_type == "Axel":

        # Landing/body control
        if (
            np.isfinite(left_knee)
            and
            left_knee > 175
        ):

            status[25] = False
            status[27] = False

        if (
            np.isfinite(right_knee)
            and
            right_knee > 175
        ):

            status[26] = False
            status[28] = False

    elif skating_type == "Flip":

        # Excessive knee closure
        if (
            np.isfinite(left_knee)
            and
            left_knee < 95
        ):

            status[23] = False
            status[25] = False

        if (
            np.isfinite(right_knee)
            and
            right_knee < 95
        ):

            status[24] = False
            status[26] = False

    elif skating_type == "Lutz":

        # Shoulder control
        if (
            np.isfinite(shoulder)
            and
            shoulder > 15
        ):

            status[11] = False
            status[12] = False

    elif skating_type == "Salchow":

        # Hip/free-leg control
        left_hip = angles[
            "left_hip"
        ]

        right_hip = angles[
            "right_hip"
        ]

        if (
            np.isfinite(left_hip)
            and
            left_hip < 45
        ):

            status[23] = False
            status[25] = False

        if (
            np.isfinite(right_hip)
            and
            right_hip < 45
        ):

            status[24] = False
            status[26] = False

    elif skating_type == "Toe Loop":

        # Lower body control
        if (
            np.isfinite(left_knee)
            and
            left_knee < 95
        ):

            status[25] = False
            status[27] = False

        if (
            np.isfinite(right_knee)
            and
            right_knee < 95
        ):

            status[26] = False
            status[28] = False

    return status, angles


# ============================================================
# DRAW COLORED LANDMARKS
# ============================================================

def draw_landmarks(
    frame,
    pose_landmarks,
    status
):

    if pose_landmarks is None:

        return frame

    height, width = frame.shape[:2]

    # --------------------------------------------------------
    # Draw connections
    # --------------------------------------------------------

    for connection in mp_pose.POSE_CONNECTIONS:

        start_index = connection[0]
        end_index = connection[1]

        start = pose_landmarks.landmark[
            start_index
        ]

        end = pose_landmarks.landmark[
            end_index
        ]

        x1 = int(
            start.x * width
        )

        y1 = int(
            start.y * height
        )

        x2 = int(
            end.x * width
        )

        y2 = int(
            end.y * height
        )

        start_good = status.get(
            start_index,
            True
        )

        end_good = status.get(
            end_index,
            True
        )

        # GREEN if both joints are correct
        # RED if either joint is wrong
        if (
            start_good
            and
            end_good
        ):

            color = (
                0,
                255,
                0
            )

        else:

            color = (
                0,
                0,
                255
            )

        cv2.line(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            3
        )

    # --------------------------------------------------------
    # Draw landmarks
    # --------------------------------------------------------

    for index, landmark in enumerate(
        pose_landmarks.landmark
    ):

        x = int(
            landmark.x * width
        )

        y = int(
            landmark.y * height
        )

        if status.get(
            index,
            True
        ):

            # GREEN
            color = (
                0,
                255,
                0
            )

        else:

            # RED
            color = (
                0,
                0,
                255
            )

        cv2.circle(
            frame,
            (x, y),
            7,
            color,
            -1
        )

        cv2.circle(
            frame,
            (x, y),
            9,
            (255, 255, 255),
            1
        )

    return frame


# ============================================================
# FEEDBACK GENERATION
# ============================================================

def generate_feedback(
    angles,
    skating_type
):

    feedback = []

    left_knee = angles[
        "left_knee"
    ]

    right_knee = angles[
        "right_knee"
    ]

    left_elbow = angles[
        "left_elbow"
    ]

    right_elbow = angles[
        "right_elbow"
    ]

    shoulder = angles[
        "shoulder_tilt"
    ]

    # --------------------------------------------------------
    # Knee
    # --------------------------------------------------------

    if (
        np.isfinite(left_knee)
        and
        np.isfinite(right_knee)
    ):

        if min(
            left_knee,
            right_knee
        ) < 105:

            feedback.append(
                "KNEE: Too closed. "
                "Improve controlled knee extension."
            )

        elif max(
            left_knee,
            right_knee
        ) > 175:

            feedback.append(
                "KNEE: Too straight. "
                "Maintain controlled knee flexion."
            )

        else:

            feedback.append(
                "KNEE: Good position."
            )

    # --------------------------------------------------------
    # Elbow
    # --------------------------------------------------------

    if (
        np.isfinite(left_elbow)
        and
        np.isfinite(right_elbow)
    ):

        if min(
            left_elbow,
            right_elbow
        ) < 55:

            feedback.append(
                "ARM: Arms are too closed."
            )

        elif max(
            left_elbow,
            right_elbow
        ) > 175:

            feedback.append(
                "ARM: Arms are too open."
            )

        else:

            feedback.append(
                "ARM: Good position."
            )

    # --------------------------------------------------------
    # Shoulder
    # --------------------------------------------------------

    if np.isfinite(shoulder):

        if shoulder > 15:

            feedback.append(
                "SHOULDER: Tilt is high. "
                "Keep shoulders more stable."
            )

        else:

            feedback.append(
                "SHOULDER: Good alignment."
            )

    # --------------------------------------------------------
    # Skill-specific feedback
    # --------------------------------------------------------

    if skating_type == "Axel":

        feedback.append(
            "AXEL: Check forward take-off "
            "and free-leg/arm synchronization."
        )

        feedback.append(
            "AXEL: Maintain controlled landing "
            "with knee flexion."
        )

    elif skating_type == "Flip":

        feedback.append(
            "FLIP: Check inside-edge preparation "
            "and toe-pick timing."
        )

        feedback.append(
            "FLIP: Avoid opening the shoulders too early."
        )

    elif skating_type == "Lutz":

        feedback.append(
            "LUTZ: Check back outside-edge "
            "preparation."
        )

        feedback.append(
            "LUTZ: Maintain counter-rotation "
            "before take-off."
        )

    elif skating_type == "Salchow":

        feedback.append(
            "SALCHOW: Check inside-edge preparation "
            "and free-leg swing."
        )

        feedback.append(
            "SALCHOW: Coordinate hip and shoulder rotation."
        )

    elif skating_type == "Toe Loop":

        feedback.append(
            "TOE LOOP: Check toe-pick entry "
            "and timing."
        )

        feedback.append(
            "TOE LOOP: Maintain controlled "
            "landing knee flexion."
        )

    return feedback


# ============================================================
# LOAD MODEL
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

def extract_video_data(
    video_path
):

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

    # Select 30 equally spaced frames
    # so that the entire skating movement
    # is represented as a sequence.

    indexes = np.linspace(
        0,
        len(pose_data) - 1,
        SEQ_LEN
    ).astype(int)

    selected = pose_data[
        indexes
    ]

    sequence = normalize_sequence(
        selected
    )

    X = sequence[
        np.newaxis,
        :,
        :
    ]

    X = (
        X - scaler["mean"]
    ) / scaler["std"]

    probabilities = model.predict(
        X,
        verbose=0
    )[0]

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
        "GREEN = GOOD / ACCEPTABLE"
    )

    print(
        "RED = NEEDS IMPROVEMENT"
    )

    print(
        "Press Q to stop."
    )

    # Output video writer
    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    writer = cv2.VideoWriter(
        OUTPUT_VIDEO,
        fourcc,
        fps,
        (width, height)
    )

    # Angle history for graph
    history = {
        "left_knee": [],
        "right_knee": [],
        "left_elbow": [],
        "right_elbow": [],
        "shoulder_tilt": []
    }

    for frame_number in range(
        len(frames)
    ):

        frame = frames[
            frame_number
        ].copy()

        result = pose_results[
            frame_number
        ]

        # ----------------------------------------------------
        # Pose detected
        # ----------------------------------------------------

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

            status, angles = check_positions(
                points,
                predicted_label
            )

            # Save angles
            for key in history:

                history[key].append(
                    angles[key]
                )

            # Draw green/red landmarks
            frame = draw_landmarks(
                frame,
                result.pose_landmarks,
                status
            )

            # ------------------------------------------------
            # TOP INFORMATION PANEL
            # ------------------------------------------------

            cv2.rectangle(
                frame,
                (5, 5),
                (500, 125),
                (0, 0, 0),
                -1
            )

            cv2.putText(
                frame,
                f"SKATING TYPE: {predicted_label}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"CONFIDENCE: {confidence * 100:.1f}%",
                (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "GREEN = GOOD",
                (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "RED = IMPROVE",
                (200, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2
            )

            # ------------------------------------------------
            # ANGLE PANEL
            # ------------------------------------------------

            left_knee = safe_float(
                angles["left_knee"]
            )

            right_knee = safe_float(
                angles["right_knee"]
            )

            left_elbow = safe_float(
                angles["left_elbow"]
            )

            right_elbow = safe_float(
                angles["right_elbow"]
            )

            shoulder = safe_float(
                angles["shoulder_tilt"]
            )

            cv2.putText(
                frame,
                f"L Knee: {left_knee:.0f}   "
                f"R Knee: {right_knee:.0f}",
                (20, 155),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1
            )

            cv2.putText(
                frame,
                f"L Elbow: {left_elbow:.0f}   "
                f"R Elbow: {right_elbow:.0f}",
                (20, 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1
            )

            cv2.putText(
                frame,
                f"Shoulder Tilt: {shoulder:.0f}",
                (20, 205),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1
            )

            # ------------------------------------------------
            # FRAME NUMBER
            # ------------------------------------------------

            cv2.putText(
                frame,
                f"Frame: {frame_number + 1}/{len(frames)}",
                (20, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )

        else:

            # ------------------------------------------------
            # Pose not detected
            # ------------------------------------------------

            cv2.putText(
                frame,
                "POSE NOT DETECTED",
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

            cv2.putText(
                frame,
                f"Detected Skill: {predicted_label}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

        # ----------------------------------------------------
        # Write output video
        # ----------------------------------------------------

        writer.write(
            frame
        )

        # ----------------------------------------------------
        # SHOW VIDEO
        # ----------------------------------------------------

        cv2.imshow(
            "Skating Type Detection - MediaPipe + BiLSTM",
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

    return history


# ============================================================
# SHOW ANGLE GRAPH
# ============================================================

def show_angle_graph(
    history,
    predicted_label
):

    plt.figure(
        figsize=(10, 6)
    )

    for name, values in history.items():

        if len(values) == 0:
            continue

        plt.plot(
            values,
            label=name.replace(
                "_",
                " "
            ).title()
        )

    plt.xlabel(
        "Video Frame"
    )

    plt.ylabel(
        "Angle (degrees)"
    )

    plt.title(
        "Skating Technique Angle Analysis - "
        + predicted_label
    )

    plt.legend()

    plt.grid(
        True
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_GRAPH,
        dpi=200
    )

    plt.show()


# ============================================================
# FINAL REPORT
# ============================================================

def print_final_report(
    predicted_label,
    confidence,
    probabilities,
    encoder,
    sequence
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
    print("              TECHNIQUE FEEDBACK")
    print("=" * 60)

    # Analyze middle portion of sequence
    middle = sequence[
        SEQ_LEN // 3:
        (2 * SEQ_LEN) // 3
    ]

    collected = []

    for frame_points in middle:

        points = frame_points.reshape(
            33,
            3
        )

        _, angles = check_positions(
            points,
            predicted_label
        )

        collected.append(
            angles
        )

    final_angles = {}

    for key in collected[0].keys():

        values = []

        for item in collected:

            value = safe_float(
                item[key]
            )

            if np.isfinite(value):

                values.append(
                    value
                )

        if values:

            final_angles[key] = float(
                np.median(values)
            )

        else:

            final_angles[key] = float(
                "nan"
            )

    feedback = generate_feedback(
        final_angles,
        predicted_label
    )

    for i, item in enumerate(
        feedback,
        1
    ):

        print(
            f"{i}. {item}"
        )

    print("\nImportant:")
    print(
        "The red/green visualization uses "
        "prototype angle thresholds. It is not "
        "an official figure-skating judging system."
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

    # --------------------------------------------------------
    # Input video
    # --------------------------------------------------------

    video_path = input(
        "\nEnter full path of skating video: "
    ).strip()

    # Remove quotes if user pasted:
    # "C:\video.mp4"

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
            r"Example:"
        )

        print(
            r"C:\Users\LENOVO\Desktop\skating\test.mp4"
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

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model, encoder, scaler = (
        load_saved_model()
    )

    # --------------------------------------------------------
    # Read video
    # --------------------------------------------------------

    frames, pose_results, pose_data = (
        extract_video_data(
            video_path
        )
    )

    # --------------------------------------------------------
    # Get video properties
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    print(
        "\nRunning BiLSTM prediction..."
    )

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

    # --------------------------------------------------------
    # Print result
    # --------------------------------------------------------

    print_final_report(
        predicted_label,
        confidence,
        probabilities,
        encoder,
        sequence
    )

    # --------------------------------------------------------
    # Play video
    # --------------------------------------------------------

    history = play_video_with_landmarks(
        frames,
        pose_results,
        predicted_label,
        confidence,
        fps,
        width,
        height
    )

    # --------------------------------------------------------
    # Graph
    # --------------------------------------------------------

    show_angle_graph(
        history,
        predicted_label
    )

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
        f"\nAnnotated video:"
        f"\n{OUTPUT_VIDEO}"
    )

    print(
        f"\nAngle graph:"
        f"\n{OUTPUT_GRAPH}"
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()
