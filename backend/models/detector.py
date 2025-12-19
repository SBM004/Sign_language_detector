"""Sign Language Detector Model"""
import cv2
import numpy as np
import mediapipe as mp
import pickle
import os
from pathlib import Path
from ..utils.image_processor import ImageProcessor
from ..utils import config


class SignLanguageDetector:
    """Enhanced ASL Sign Language Detector"""
    
    def __init__(self, model_path=None):
        # Initialize MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=config.MAX_NUM_HANDS,
            min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE
        )
        
        # Initialize MediaPipe Pose
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE
        )
        
        # Initialize image processor
        self.image_processor = ImageProcessor()
        
        # Model configuration
        self.model_path = model_path or config.MODEL_PATH
        self.model = None
        self.prev_landmarks = []
        
        # Common ASL signs
        self.signs = {
            0: "HELLO",
            1: "THANK YOU",
            2: "YES",
            3: "NO",
            4: "PLEASE",
        }
        
        # Load model if exists
        if os.path.exists(self.model_path):
            self.load_model()
    
    def load_model(self):
        """Load trained model from file"""
        try:
            with open(self.model_path, 'rb') as f:
                self.model = pickle.load(f)
            print(f"Model loaded from {self.model_path}")
        except Exception as e:
            print(f"Error loading model: {e}")
            self.model = None
    
    def extract_features(self, image):
        """Extract MediaPipe landmarks and image features"""
        EXPECTED_FEATURE_LENGTH = config.EXPECTED_FEATURE_LENGTH
        
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Process hands with MediaPipe
        hand_results = self.hands.process(image_rgb)
        pose_results = self.pose.process(image_rgb)
        
        features = []
        
        # Extract hand features
        if hand_results.multi_hand_landmarks:
            handedness = [hand_info.classification[0].label 
                         for hand_info in hand_results.multi_handedness]
            
            num_hands = min(len(hand_results.multi_hand_landmarks), config.MAX_NUM_HANDS)
            hands_sorted = []
            
            if num_hands == 2:
                for hand_label in ["Left", "Right"]:
                    for idx, label in enumerate(handedness):
                        if label == hand_label:
                            hands_sorted.append(hand_results.multi_hand_landmarks[idx])
            else:
                hands_sorted = hand_results.multi_hand_landmarks
            
            for hand_idx, hand_landmarks in enumerate(hands_sorted):
                for landmark in hand_landmarks.landmark:
                    features.extend([landmark.x, landmark.y, landmark.z])
                
                # Add velocity features
                if hasattr(self, 'prev_landmarks') and hand_idx < len(self.prev_landmarks):
                    prev_hand = self.prev_landmarks[hand_idx]
                    for i, landmark in enumerate(hand_landmarks.landmark):
                        if i < len(prev_hand):
                            dx = landmark.x - prev_hand[i][0]
                            dy = landmark.y - prev_hand[i][1]
                            dz = landmark.z - prev_hand[i][2]
                            features.extend([dx, dy, dz])
                        else:
                            features.extend([0, 0, 0])
            
            # Store current landmarks
            self.prev_landmarks = [
                [(lm.x, lm.y, lm.z) for lm in hand.landmark]
                for hand in hands_sorted
            ]
            
            # Pad for missing hand
            if num_hands == 1:
                features.extend([0] * (21 * 3))
                if hasattr(self, 'prev_landmarks'):
                    features.extend([0] * (21 * 3))
        else:
            self.prev_landmarks = []
            features.extend([0] * (2 * 21 * 3 * 2))
        
        # Extract pose features
        if pose_results.pose_landmarks:
            upper_body_indices = [
                self.mp_pose.PoseLandmark.LEFT_SHOULDER,
                self.mp_pose.PoseLandmark.RIGHT_SHOULDER,
                self.mp_pose.PoseLandmark.LEFT_ELBOW,
                self.mp_pose.PoseLandmark.RIGHT_ELBOW,
                self.mp_pose.PoseLandmark.LEFT_WRIST,
                self.mp_pose.PoseLandmark.RIGHT_WRIST,
                self.mp_pose.PoseLandmark.NOSE
            ]
            
            for idx in upper_body_indices:
                landmark = pose_results.pose_landmarks.landmark[idx]
                features.extend([landmark.x, landmark.y, landmark.z])
        else:
            features.extend([0] * (7 * 3))
        
        # Pad or truncate to expected length
        if len(features) < EXPECTED_FEATURE_LENGTH:
            features.extend([0] * (EXPECTED_FEATURE_LENGTH - len(features)))
        elif len(features) > EXPECTED_FEATURE_LENGTH:
            features = features[:EXPECTED_FEATURE_LENGTH]
        
        return features
    
    def predict_sign(self, features):
        """Predict ASL sign from features"""
        if self.model is None:
            return None
        
        features = np.array(features).reshape(1, -1)
        prediction = self.model.predict(features)[0]
        sign_name = self.signs.get(prediction, "Unknown")
        
        return prediction, sign_name
    
    def predict_from_frame(self, frame):
        """Predict ASL sign from a single frame"""
        features = self.extract_features(frame)
        return self.predict_sign(features)
    
    def cleanup(self):
        """Release resources"""
        if hasattr(self, 'hands'):
            self.hands.close()
        if hasattr(self, 'pose'):
            self.pose.close()
