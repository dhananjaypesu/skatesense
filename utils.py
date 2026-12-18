import os
import cv2
import joblib
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
import json
from flask import current_app
from datetime import datetime
import threading
import time

class SkatingAnalyzer:
    def __init__(self, app=None):
        self.app = app
        self.mp_pose = mp.solutions.pose
        self.model = None
        self.encoder = None
        self.scaler = None
        self.is_loaded = False
        self.streaming_active = False
        self.streaming_thread = None
        
        # Config
        self.SEQ_LEN = 30
        self.N_FEATURES = 99
        
        # Colors (BGR)
        self.GREEN = (0, 255, 0)
        self.RED = (0, 0, 255)
        self.WHITE = (255, 255, 255)
        self.BLACK = (0, 0, 0)
        self.YELLOW = (0, 255, 255)
        self.CYAN = (255, 255, 0)
        self.ORANGE = (0, 165, 255)
        
        # Angle connections for visualization
        self.ANGLE_CONNECTIONS = {
            "left_knee": (23, 25, 27),
            "right_knee": (24, 26, 28),
            "left_elbow": (11, 13, 15),
            "right_elbow": (12, 14, 16),
            "left_hip": (11, 23, 25),
            "right_hip": (12, 24, 26),
        }
        
        # Angle thresholds
        self.ANGLE_RANGES = {
            "left_knee": (105, 175),
            "right_knee": (105, 175),
            "left_elbow": (55, 175),
            "right_elbow": (55, 175),
            "left_hip": (45, 180),
            "right_hip": (45, 180),
            "shoulder_tilt": (0, 15)
        }
        
        # Skill-specific checks
        self.SKILL_CHECKS = {
            "Axel": {
                "left_knee": (None, 175),
                "right_knee": (None, 175)
            },
            "Flip": {
                "left_knee": (95, None),
                "right_knee": (95, None)
            },
            "Lutz": {
                "shoulder_tilt": (None, 15)
            },
            "Salchow": {
                "left_hip": (45, None),
                "right_hip": (45, None)
            },
            "Toe Loop": {
                "left_knee": (95, None),
                "right_knee": (95, None)
            }
        }
    
    def load_model(self):
        """Load the trained model files"""
        try:
            model_path = os.path.join(current_app.root_path, current_app.config['MODEL_FILE'])
            label_path = os.path.join(current_app.root_path, current_app.config['LABEL_FILE'])
            scaler_path = os.path.join(current_app.root_path, current_app.config['SCALER_FILE'])
            
            if not all(os.path.exists(p) for p in [model_path, label_path, scaler_path]):
                return False, f"Model files not found. Please place them in model_files/ directory."
            
            self.model = load_model(model_path)
            self.encoder = joblib.load(label_path)
            self.scaler = joblib.load(scaler_path)
            self.is_loaded = True
            return True, "Model loaded successfully"
        except Exception as e:
            return False, f"Error loading model: {str(e)}"
    
    def safe_float(self, value):
        try:
            return float(np.asarray(value).squeeze())
        except Exception:
            return float("nan")
    
    def calculate_angle(self, a, b, c):
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
        c = np.asarray(c, dtype=np.float32)
        
        ba = a - b
        bc = c - b
        
        denominator = np.linalg.norm(ba) * np.linalg.norm(bc)
        if denominator < 1e-8:
            return float("nan")
        
        cosine_value = np.dot(ba, bc) / denominator
        cosine_value = np.clip(cosine_value, -1.0, 1.0)
        angle = np.degrees(np.arccos(cosine_value))
        return self.safe_float(angle)
    
    def get_angles(self, points):
        points = np.asarray(points)
        angles = {}
        
        angles["left_knee"] = self.calculate_angle(points[23], points[25], points[27])
        angles["right_knee"] = self.calculate_angle(points[24], points[26], points[28])
        angles["left_elbow"] = self.calculate_angle(points[11], points[13], points[15])
        angles["right_elbow"] = self.calculate_angle(points[12], points[14], points[16])
        angles["left_hip"] = self.calculate_angle(points[11], points[23], points[25])
        angles["right_hip"] = self.calculate_angle(points[12], points[24], points[26])
        
        shoulder_vector = points[12, :2] - points[11, :2]
        shoulder_tilt = np.degrees(np.arctan2(shoulder_vector[1], shoulder_vector[0]))
        angles["shoulder_tilt"] = abs(self.safe_float(shoulder_tilt))
        
        return angles
    
    def normalize_sequence(self, sequence):
        sequence = np.asarray(sequence, dtype=np.float32)
        sequence = sequence.reshape(-1, 33, 3)
        output = sequence.copy()
        
        for t in range(len(sequence)):
            hip_center = (sequence[t, 23, :2] + sequence[t, 24, :2]) / 2.0
            shoulder_width = np.linalg.norm(sequence[t, 11, :2] - sequence[t, 12, :2])
            if shoulder_width < 1e-4:
                shoulder_width = 1.0
            output[t, :, :2] = (sequence[t, :, :2] - hip_center) / shoulder_width
        
        return output.reshape(len(sequence), self.N_FEATURES)
    
    def check_positions(self, points, skating_type):
        angles = self.get_angles(points)
        angle_status = {}
        
        # Default all good
        for key in angles:
            angle_status[key] = True
        
        # Check each angle against thresholds
        for key, (min_val, max_val) in self.ANGLE_RANGES.items():
            if key not in angles:
                continue
            val = angles[key]
            if not np.isfinite(val):
                angle_status[key] = False
                continue
            
            if min_val is not None and val < min_val:
                angle_status[key] = False
            if max_val is not None and val > max_val:
                angle_status[key] = False
        
        # Skill-specific checks
        if skating_type in self.SKILL_CHECKS:
            for key, (min_val, max_val) in self.SKILL_CHECKS[skating_type].items():
                if key not in angles:
                    continue
                val = angles[key]
                if np.isfinite(val):
                    if min_val is not None and val < min_val:
                        angle_status[key] = False
                    if max_val is not None and val > max_val:
                        angle_status[key] = False
                else:
                    angle_status[key] = False
        
        overall_good = all(angle_status.values())
        return angle_status, angles, overall_good
    
    def generate_feedback(self, angles, angle_status):
        feedback = []
        
        if not angle_status.get("left_knee", True):
            val = angles.get("left_knee", float("nan"))
            if np.isfinite(val):
                if val < 105:
                    feedback.append(f"LEFT KNEE LOW ({val:.0f}°)")
                elif val > 175:
                    feedback.append(f"LEFT KNEE TOO STRAIGHT ({val:.0f}°)")
        
        if not angle_status.get("right_knee", True):
            val = angles.get("right_knee", float("nan"))
            if np.isfinite(val):
                if val < 105:
                    feedback.append(f"RIGHT KNEE LOW ({val:.0f}°)")
                elif val > 175:
                    feedback.append(f"RIGHT KNEE TOO STRAIGHT ({val:.0f}°)")
        
        if not angle_status.get("left_elbow", True):
            val = angles.get("left_elbow", float("nan"))
            if np.isfinite(val):
                if val < 55:
                    feedback.append(f"LEFT ARM TOO CLOSED ({val:.0f}°)")
                elif val > 175:
                    feedback.append(f"LEFT ARM TOO OPEN ({val:.0f}°)")
        
        if not angle_status.get("right_elbow", True):
            val = angles.get("right_elbow", float("nan"))
            if np.isfinite(val):
                if val < 55:
                    feedback.append(f"RIGHT ARM TOO CLOSED ({val:.0f}°)")
                elif val > 175:
                    feedback.append(f"RIGHT ARM TOO OPEN ({val:.0f}°)")
        
        if not angle_status.get("left_hip", True):
            val = angles.get("left_hip", float("nan"))
            if np.isfinite(val):
                feedback.append(f"LEFT HIP ANGLE LOW ({val:.0f}°)")
        
        if not angle_status.get("right_hip", True):
            val = angles.get("right_hip", float("nan"))
            if np.isfinite(val):
                feedback.append(f"RIGHT HIP ANGLE LOW ({val:.0f}°)")
        
        if not angle_status.get("shoulder_tilt", True):
            val = angles.get("shoulder_tilt", float("nan"))
            if np.isfinite(val):
                feedback.append(f"SHOULDER TILT HIGH ({val:.0f}°)")
        
        return feedback
    
    def analyze_video(self, video_path, progress_callback=None, stream=False):
        """Analyze video with optional real-time streaming"""
        if not self.is_loaded:
            success, msg = self.load_model()
            if not success:
                return None, msg
        
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return None, "Could not open video"
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            if fps <= 0:
                fps = 30
            
            # Store only pose data
            pose_data = []
            corrections_data = []
            
            print(f"Processing video: {total_frames} frames")
            print("Press 'q' to stop streaming (if streaming is enabled)")
            
            # Process video - store only what we need
            with self.mp_pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            ) as pose:
                
                frame_count = 0
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    result = pose.process(rgb)
                    
                    if result.pose_landmarks:
                        values = []
                        for landmark in result.pose_landmarks.landmark:
                            values.extend([landmark.x, landmark.y, landmark.z])
                        pose_data.append(values)
                    else:
                        pose_data.append([0.0] * 99)
                    
                    if progress_callback:
                        progress = int((frame_count / total_frames) * 50)
                        progress_callback(progress, f"Extracting poses {frame_count}/{total_frames}")
                    
                    frame_count += 1
            
            cap.release()
            
            print(f"Extracted {len(pose_data)} pose frames")
            
            if len(pose_data) < self.SEQ_LEN:
                return None, f"Not enough pose data ({len(pose_data)} frames, need {self.SEQ_LEN})"
            
            # Make prediction
            indexes = np.linspace(0, len(pose_data) - 1, self.SEQ_LEN).astype(int)
            selected = np.asarray(pose_data, dtype=np.float32)[indexes]
            sequence = self.normalize_sequence(selected)
            X = sequence[np.newaxis, :, :]
            X = (X - self.scaler["mean"]) / self.scaler["std"]
            
            probabilities = self.model.predict(X, verbose=0)[0]
            sorted_indexes = np.argsort(probabilities)[::-1]
            predicted_index = sorted_indexes[0]
            predicted_label = self.encoder.classes_[predicted_index]
            confidence = probabilities[predicted_index]
            
            print(f"Predicted: {predicted_label} with {confidence*100:.1f}% confidence")
            
            # Process with streaming
            corrections_data, total_issues, issue_frames = self.process_with_streaming(
                video_path, predicted_label, progress_callback, total_frames, stream
            )
            
            # Create result video
            result_path = self.create_annotated_video_stream(
                video_path, predicted_label, confidence, corrections_data
            )
            
            return {
                'predicted_type': predicted_label,
                'confidence': float(confidence),
                'probabilities': probabilities.tolist(),
                'total_frames': total_frames,
                'fps': fps,
                'corrections_data': corrections_data,
                'total_issues': total_issues,
                'issue_frames': issue_frames,
                'result_video_path': result_path,
                'overall_status': 'good' if total_issues == 0 else 'needs_improvement'
            }, None
            
        except Exception as e:
            return None, f"Analysis error: {str(e)}"
    
    def process_with_streaming(self, video_path, predicted_label, progress_callback, total_frames, stream=True):
        """Process video with real-time streaming"""
        corrections_data = []
        total_issues = 0
        issue_frames = []
        
        cap = cv2.VideoCapture(video_path)
        frame_count = 0
        
        # Create a window for streaming
        window_name = "Skating Analysis - Live"
        if stream:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, 960, 720)
            cv2.moveWindow(window_name, 100, 50)
        
        with self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as pose:
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = pose.process(rgb)
                
                frame_corrections = {
                    'frame': frame_count,
                    'issues': [],
                    'angle_status': {},
                    'angles': {},
                    'overall_good': True
                }
                
                display_frame = frame.copy()
                
                if result.pose_landmarks:
                    points = np.array([[lm.x, lm.y, lm.z] for lm in result.pose_landmarks.landmark])
                    angle_status, angles, overall_good = self.check_positions(points, predicted_label)
                    feedback = self.generate_feedback(angles, angle_status)
                    
                    frame_corrections['angle_status'] = angle_status
                    frame_corrections['angles'] = angles
                    frame_corrections['overall_good'] = overall_good
                    frame_corrections['issues'] = feedback
                    
                    if not overall_good:
                        total_issues += 1
                        issue_frames.append(frame_count)
                    
                    # Draw on display frame
                    display_frame = self.draw_landmarks(display_frame, result.pose_landmarks, angle_status)
                    
                    for angle_name in ["left_knee", "right_knee", "left_elbow", "right_elbow", "left_hip", "right_hip"]:
                        display_frame = self.draw_angle_label(
                            display_frame, result.pose_landmarks, angle_name,
                            angles.get(angle_name, float("nan")),
                            angle_status.get(angle_name, True)
                        )
                    
                    display_frame = self.draw_shoulder_angle(
                        display_frame, result.pose_landmarks,
                        angles.get("shoulder_tilt", float("nan")),
                        angle_status.get("shoulder_tilt", True)
                    )
                    
                    display_frame = self.draw_top_panel(display_frame, predicted_label, 0.0, overall_good)
                    display_frame = self.draw_angle_panel(display_frame, angles, angle_status)
                    display_frame = self.draw_feedback_panel(display_frame, feedback)
                else:
                    frame_corrections['issues'] = ['Pose not detected']
                    frame_corrections['overall_good'] = False
                    total_issues += 1
                    issue_frames.append(frame_count)
                    
                    cv2.putText(display_frame, "POSE NOT DETECTED", (50, 100),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, self.RED, 2, cv2.LINE_AA)
                
                # Add frame info
                cv2.putText(
                    display_frame,
                    f"Frame: {frame_count + 1}/{total_frames} | Status: {'✓ GOOD' if frame_corrections['overall_good'] else '⚠ NEEDS IMPROVEMENT'}",
                    (20, display_frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    self.GREEN if frame_corrections['overall_good'] else self.RED,
                    2,
                    cv2.LINE_AA
                )
                
                # Show streaming
                if stream:
                    cv2.imshow(window_name, display_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        print("Streaming stopped by user")
                        break
                
                corrections_data.append(frame_corrections)
                
                if progress_callback:
                    progress = 50 + int((frame_count / total_frames) * 50)
                    progress_callback(progress, f"Analyzing {frame_count}/{total_frames}")
                
                frame_count += 1
        
        cap.release()
        if stream:
            cv2.destroyWindow(window_name)
        
        return corrections_data, total_issues, issue_frames
    
    def create_annotated_video_stream(self, video_path, predicted_label, confidence, corrections_data):
        """Create annotated video by streaming"""
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return None
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0:
                fps = 30
            
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_filename = f"result_{timestamp}.mp4"
            output_path = os.path.join(
                current_app.root_path,
                current_app.config['UPLOAD_FOLDER'],
                output_filename
            )
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            frame_count = 0
            
            with self.mp_pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            ) as pose:
                
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    annotated = frame.copy()
                    
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    result = pose.process(rgb)
                    
                    if result.pose_landmarks and frame_count < len(corrections_data):
                        frame_data = corrections_data[frame_count]
                        angle_status = frame_data.get('angle_status', {})
                        angles = frame_data.get('angles', {})
                        overall_good = frame_data.get('overall_good', True)
                        
                        annotated = self.draw_landmarks(annotated, result.pose_landmarks, angle_status)
                        
                        for angle_name in ["left_knee", "right_knee", "left_elbow", "right_elbow", "left_hip", "right_hip"]:
                            annotated = self.draw_angle_label(
                                annotated, result.pose_landmarks, angle_name,
                                angles.get(angle_name, float("nan")),
                                angle_status.get(angle_name, True)
                            )
                        
                        annotated = self.draw_shoulder_angle(
                            annotated, result.pose_landmarks,
                            angles.get("shoulder_tilt", float("nan")),
                            angle_status.get("shoulder_tilt", True)
                        )
                        
                        annotated = self.draw_top_panel(annotated, predicted_label, confidence, overall_good)
                        annotated = self.draw_angle_panel(annotated, angles, angle_status)
                        
                        feedback = self.generate_feedback(angles, angle_status)
                        annotated = self.draw_feedback_panel(annotated, feedback)
                    
                    cv2.putText(
                        annotated,
                        f"Frame: {frame_count + 1}/{len(corrections_data)}",
                        (20, height - 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.50,
                        self.WHITE,
                        2,
                        cv2.LINE_AA
                    )
                    
                    writer.write(annotated)
                    frame_count += 1
            
            cap.release()
            writer.release()
            
            return output_filename
            
        except Exception as e:
            print(f"Error creating video: {str(e)}")
            return None
    
    # Drawing methods
    def draw_landmarks(self, frame, pose_landmarks, angle_status):
        height, width = frame.shape[:2]
        
        for connection in self.mp_pose.POSE_CONNECTIONS:
            start = pose_landmarks.landmark[connection[0]]
            end = pose_landmarks.landmark[connection[1]]
            x1, y1 = int(start.x * width), int(start.y * height)
            x2, y2 = int(end.x * width), int(end.y * height)
            cv2.line(frame, (x1, y1), (x2, y2), self.GREEN, 3)
        
        wrong_landmarks = set()
        for angle_name, is_good in angle_status.items():
            if not is_good and angle_name in self.ANGLE_CONNECTIONS:
                for idx in self.ANGLE_CONNECTIONS[angle_name]:
                    wrong_landmarks.add(idx)
        
        for idx, landmark in enumerate(pose_landmarks.landmark):
            x, y = int(landmark.x * width), int(landmark.y * height)
            color = self.RED if idx in wrong_landmarks else self.GREEN
            cv2.circle(frame, (x, y), 7, color, -1)
            cv2.circle(frame, (x, y), 9, self.WHITE, 1)
        
        return frame
    
    def draw_angle_label(self, frame, pose_landmarks, angle_name, angle_value, is_good):
        if not np.isfinite(angle_value) or angle_name not in self.ANGLE_CONNECTIONS:
            return frame
        
        height, width = frame.shape[:2]
        a_idx, b_idx, c_idx = self.ANGLE_CONNECTIONS[angle_name]
        
        a = pose_landmarks.landmark[a_idx]
        b = pose_landmarks.landmark[b_idx]
        c = pose_landmarks.landmark[c_idx]
        
        ax, ay = int(a.x * width), int(a.y * height)
        bx, by = int(b.x * width), int(b.y * height)
        cx, cy = int(c.x * width), int(c.y * height)
        
        color = self.GREEN if is_good else self.RED
        
        cv2.line(frame, (bx, by), (ax, ay), color, 4)
        cv2.line(frame, (bx, by), (cx, cy), color, 4)
        cv2.circle(frame, (bx, by), 8, color, -1)
        
        label = f"{angle_name.replace('_', ' ').title()}: {angle_value:.0f}°"
        cv2.putText(frame, label, (bx + 15, by - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2, cv2.LINE_AA)
        
        return frame
    
    def draw_shoulder_angle(self, frame, pose_landmarks, angle_value, is_good):
        if not np.isfinite(angle_value):
            return frame
        
        height, width = frame.shape[:2]
        left = pose_landmarks.landmark[11]
        right = pose_landmarks.landmark[12]
        
        x1, y1 = int(left.x * width), int(left.y * height)
        x2, y2 = int(right.x * width), int(right.y * height)
        
        color = self.GREEN if is_good else self.RED
        cv2.line(frame, (x1, y1), (x2, y2), color, 5)
        
        center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
        label = f"Shoulder Tilt: {angle_value:.0f}°"
        cv2.putText(frame, label, (max(5, center_x - 70), max(25, center_y - 15)),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2, cv2.LINE_AA)
        
        return frame
    
    def draw_top_panel(self, frame, predicted_label, confidence, overall_good):
        cv2.rectangle(frame, (5, 5), (570, 125), self.BLACK, -1)
        
        cv2.putText(frame, f"SKATING TYPE: {predicted_label}", (20, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.70, self.WHITE, 2, cv2.LINE_AA)
        cv2.putText(frame, f"CONFIDENCE: {confidence * 100:.1f}%", (20, 65),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.62, self.WHITE, 2, cv2.LINE_AA)
        
        status_text = "POSE: CORRECT" if overall_good else "POSE: IMPROVE"
        status_color = self.GREEN if overall_good else self.RED
        cv2.putText(frame, status_text, (20, 100),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2, cv2.LINE_AA)
        
        # Legend
        cv2.circle(frame, (365, 96), 7, self.GREEN, -1)
        cv2.putText(frame, "GOOD", (380, 101), cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.GREEN, 1, cv2.LINE_AA)
        cv2.circle(frame, (450, 96), 7, self.RED, -1)
        cv2.putText(frame, "WRONG", (465, 101), cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.RED, 1, cv2.LINE_AA)
        
        return frame
    
    def draw_angle_panel(self, frame, angles, angle_status):
        height, width = frame.shape[:2]
        
        panel_x1, panel_x2 = width - 280, width - 5
        panel_y1, panel_y2 = 135, 390
        
        cv2.rectangle(frame, (panel_x1, panel_y1), (panel_x2, panel_y2), self.BLACK, -1)
        cv2.putText(frame, "ANGLE ANALYSIS", (panel_x1 + 10, panel_y1 + 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.55, self.WHITE, 2, cv2.LINE_AA)
        
        angle_items = [
            ("L Knee", "left_knee"), ("R Knee", "right_knee"),
            ("L Elbow", "left_elbow"), ("R Elbow", "right_elbow"),
            ("L Hip", "left_hip"), ("R Hip", "right_hip"),
            ("Shoulder", "shoulder_tilt")
        ]
        
        y = panel_y1 + 52
        for display_name, key in angle_items:
            value = angles.get(key, float("nan"))
            good = angle_status.get(key, True)
            color = self.GREEN if good else self.RED
            
            text = f"{display_name}: {value:.0f}°" if np.isfinite(value) else f"{display_name}: N/A"
            cv2.putText(frame, text, (panel_x1 + 10, y), cv2.FONT_HERSHEY_SIMPLEX,
                       0.45, color, 2, cv2.LINE_AA)
            y += 30
        
        return frame
    
    def draw_feedback_panel(self, frame, feedback):
        if not feedback:
            return frame
        
        height, width = frame.shape[:2]
        panel_height = min(40 + len(feedback) * 28, 200)
        x1, y1, x2 = 5, 135, min(430, width - 5)
        y2 = y1 + panel_height
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), self.BLACK, -1)
        cv2.putText(frame, "CORRECTION", (x1 + 10, y1 + 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.55, self.RED, 2, cv2.LINE_AA)
        
        y = y1 + 52
        for item in feedback[:5]:
            cv2.putText(frame, item, (x1 + 10, y), cv2.FONT_HERSHEY_SIMPLEX,
                       0.43, self.RED, 1, cv2.LINE_AA)
            y += 26
        
        return frame

# Helper functions
def hash_password(password):
    """Salted, memory-hard hash (scrypt via Werkzeug)."""
    from werkzeug.security import generate_password_hash
    return generate_password_hash(password)

def verify_password(password, hashed):
    from werkzeug.security import check_password_hash
    return check_password_hash(hashed, password)

def allowed_file(filename):
    allowed_extensions = {'mp4', 'avi', 'mov', 'mkv', 'webm'}
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_extensions