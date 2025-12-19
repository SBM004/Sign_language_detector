import cv2
import numpy as np
import mediapipe as mp
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import time
from collections import Counter, deque


class ImageProcessor:
    """Class for advanced image processing techniques"""
    
    def __init__(self):
        # For background subtraction
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=16, detectShadows=False)
        
        # For frame differencing
        self.prev_frame = None
        
        # For motion history
        self.frame_buffer = deque(maxlen=10)
        
    def remove_background(self, frame):
        """Remove background from frame"""
        fg_mask = self.bg_subtractor.apply(frame)
        
        # Apply morphological operations to improve mask
        kernel = np.ones((3, 3), np.uint8)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        
        # Apply mask to original frame
        foreground = cv2.bitwise_and(frame, frame, mask=fg_mask)
        return foreground
    
    def extract_skin(self, frame):
        """Extract skin-colored regions from frame"""
        # Convert to HSV color space
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Define range for skin color in HSV
        lower_skin = np.array([0, 20, 70], dtype=np.uint8)
        upper_skin = np.array([20, 255, 255], dtype=np.uint8)
        
        # Create mask for skin detection
        skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)
        
        # Apply morphological operations
        kernel = np.ones((5, 5), np.uint8)
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
        
        # Extract skin regions
        skin = cv2.bitwise_and(frame, frame, mask=skin_mask)
        return skin
    
    def compute_optical_flow(self, frame):
        """Compute optical flow between consecutive frames"""
        # Initialize result with None
        flow = None
        flow_rgb = None
        
        # Convert current frame to grayscale
        current_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Compute optical flow if we have a previous frame
        if self.prev_frame is not None:
            prev_gray = cv2.cvtColor(self.prev_frame, cv2.COLOR_BGR2GRAY)
            
            # Calculate optical flow
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, current_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            
            # Create visualization
            magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            hsv = np.zeros_like(frame)
            hsv[..., 1] = 255
            hsv[..., 0] = angle * 180 / np.pi / 2
            hsv[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
            flow_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        
        # Update previous frame
        self.prev_frame = frame.copy()
        
        return flow, flow_rgb
    
    def extract_motion_features(self, flow):
        """Extract features from optical flow"""
        if flow is None:
            return [0] * 8  # Return zeros if no flow
        
        # Calculate statistics of the flow
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        
        # Calculate statistics
        mean_mag = np.mean(mag)
        std_mag = np.std(mag)
        max_mag = np.max(mag)
        
        # Calculate histogram of flow directions
        hist, _ = np.histogram(ang, bins=5, range=(0, 2*np.pi))
        
        # Return features
        return [mean_mag, std_mag, max_mag] + hist.tolist()
    
    def create_motion_history(self, frame):
        """Create motion history image from frame buffer"""
        # Add frame to buffer
        self.frame_buffer.append(frame.copy())
        
        # If buffer is not full, return None
        if len(self.frame_buffer) < 2:
            return None
            
        # Initialize MHI
        h, w = frame.shape[:2]
        mhi = np.zeros((h, w), dtype=np.float32)
        decay = 0.95
        
        # Process frames
        for i in range(1, len(self.frame_buffer)):
            # Calculate frame difference
            frame_diff = cv2.absdiff(
                cv2.cvtColor(self.frame_buffer[i], cv2.COLOR_BGR2GRAY),
                cv2.cvtColor(self.frame_buffer[i-1], cv2.COLOR_BGR2GRAY)
            )
            
            # Threshold to get motion regions
            _, motion_mask = cv2.threshold(frame_diff, 25, 1, cv2.THRESH_BINARY)
            
            # Update MHI
            mhi = cv2.multiply(mhi, decay)
            # mhi = cv2.add(mhi, motion_mask)
            mhi = cv2.add(mhi.astype(np.uint8), motion_mask.astype(np.uint8))

        # Normalize to 0-255 for visualization
        normalized_mhi = np.uint8(np.clip(mhi * 10, 0, 255))
        return normalized_mhi
    
    def extract_hand_contours(self, frame):
        """Extract hand contours and features"""
        # Convert to grayscale and apply blur
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Apply edge detection
        edges = cv2.Canny(blurred, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by size
        min_contour_area = 1000
        hand_contours = [c for c in contours if cv2.contourArea(c) > min_contour_area]
        
        # Extract contour features
        contour_features = []
        for contour in hand_contours:
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = float(area) / hull_area if hull_area > 0 else 0
            
            contour_features.append({
                'area': area,
                'perimeter': perimeter,
                'solidity': solidity
            })
        
        # Create result image with contours
        result = frame.copy()
        cv2.drawContours(result, hand_contours, -1, (0, 255, 0), 2)
        
        return result, contour_features
    
    def extract_contour_features(self, contour_features):
        """Convert contour features to vector"""
        if not contour_features:
            return [0] * 5  # Return zeros if no contours
        
        # Sort contours by area (largest first)
        sorted_contours = sorted(contour_features, key=lambda x: x['area'], reverse=True)
        
        # Take features from the largest contour (likely a hand)
        largest = sorted_contours[0]
        area = largest['area']
        perimeter = largest['perimeter']
        solidity = largest['solidity']
        
        # Calculate shape features
        circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
        
        # If we have a second contour (maybe second hand)
        second_area = 0
        if len(sorted_contours) > 1:
            second_area = sorted_contours[1]['area']
        
        return [area, perimeter, solidity, circularity, second_area]
    
    def process_frame(self, frame):
        """Process frame with all techniques and extract features"""
        # Remove background
        fg_frame = self.remove_background(frame)
        
        # Extract skin regions
        skin = self.extract_skin(fg_frame)
        
        # Compute optical flow
        flow, flow_vis = self.compute_optical_flow(frame)
        flow_features = self.extract_motion_features(flow)
        
        # Create motion history
        mhi = self.create_motion_history(frame)
        
        # Extract hand contours
        _, contour_features = self.extract_hand_contours(skin)
        contour_vector = self.extract_contour_features(contour_features)
        
        # Combine all features
        combined_features = flow_features + contour_vector
        
        # Create visualization
        visualization = None
        if flow_vis is not None and mhi is not None:
            # Stack the visualizations
            visualization = np.hstack([
                frame, 
                fg_frame, 
                skin,
                flow_vis,
                cv2.cvtColor(mhi, cv2.COLOR_GRAY2BGR)
            ])
        
        return combined_features, visualization


class EnhancedASLSignDetector:
    def __init__(self):
        # Initialize MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Initialize MediaPipe Pose
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Initialize image processor
        self.image_processor = ImageProcessor()
        
        # Model path
        self.model_path = "enhanced_asl_signs_model.pkl"
        self.model = None
        
        # Common ASL signs
        self.signs = {
            0: "HELLO",
            1: "THANK YOU",
            2: "YES",
            # 3: "NO",
            # 4: "PLEASE",
            # 5: "SORRY",
            # 6: "LOVE",
            # 7: "GOOD",
            # 8: "BAD",
            # 9: "HELP",
            # 10: "WANT",
            # 11: "NEED",
            # 12: "MORE",
            # 13: "STOP",
            # 14: "NAME",
            # 15: "NICE TO MEET YOU"
        }
        
        # Check if model exists, load it or prepare for training
        if os.path.exists(self.model_path):
            self.load_model()
        else:
            print("Model not found. You'll need to train a new model.")
            self.model = None

    # def extract_features(self, image):
    #     """Extract MediaPipe landmarks and advanced image features"""
    #     image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
    #     # Process hands with MediaPipe
    #     hand_results = self.hands.process(image_rgb)
        
    #     # Process pose with MediaPipe
    #     pose_results = self.pose.process(image_rgb)
        
    #     # Initialize feature list
    #     features = []
        
    #     # Extract MediaPipe hand features
    #     if hand_results.multi_hand_landmarks:
    #         # Get handedness (left or right hand)
    #         handedness = []
    #         for hand_idx, hand_info in enumerate(hand_results.multi_handedness):
    #             handedness.append(hand_info.classification[0].label)
            
    #         # Can handle up to 2 hands
    #         num_hands = min(len(hand_results.multi_hand_landmarks), 2)
            
    #         # Sort hands to ensure consistent order (left then right)
    #         hands_sorted = []
    #         if num_hands == 2:
    #             # If both hands present, order them left then right
    #             for hand_label in ["Left", "Right"]:
    #                 for idx, label in enumerate(handedness):
    #                     if label == hand_label:
    #                         hands_sorted.append(hand_results.multi_hand_landmarks[idx])
    #         else:
    #             # If only one hand, just use it
    #             hands_sorted = hand_results.multi_hand_landmarks
            
    #         # Extract features from each hand
    #         for hand_idx, hand_landmarks in enumerate(hands_sorted):
    #             # For each hand landmark
    #             for i, landmark in enumerate(hand_landmarks.landmark):
    #                 features.extend([landmark.x, landmark.y, landmark.z])
                
    #             # Add hand velocity features (if needed for dynamic signs)
    #             if hasattr(self, 'prev_landmarks') and hand_idx < len(self.prev_landmarks):
    #                 prev_hand = self.prev_landmarks[hand_idx]
    #                 for i, landmark in enumerate(hand_landmarks.landmark):
    #                     if i < len(prev_hand):
    #                         # Calculate movement from previous frame
    #                         dx = landmark.x - prev_hand[i][0]
    #                         dy = landmark.y - prev_hand[i][1]
    #                         dz = landmark.z - prev_hand[i][2]
    #                         features.extend([dx, dy, dz])
    #                     else:
    #                         features.extend([0, 0, 0])  # Padding
            
    #         # Store current landmarks for next frame velocity calculation
    #         self.prev_landmarks = []
    #         for hand_landmarks in hands_sorted:
    #             hand_data = []
    #             for landmark in hand_landmarks.landmark:
    #                 hand_data.append((landmark.x, landmark.y, landmark.z))
    #             self.prev_landmarks.append(hand_data)
            
    #         # Pad features if only one hand detected
    #         if num_hands == 1:
    #             # Add zeros for the missing hand (assuming 21 landmarks per hand)
    #             features.extend([0] * (21 * 3))
    #             # If we're using velocity features, pad those too
    #             if hasattr(self, 'prev_landmarks'):
    #                 features.extend([0] * (21 * 3))
    #     else:
    #         # No hands detected
    #         # Reset previous landmarks
    #         if hasattr(self, 'prev_landmarks'):
    #             self.prev_landmarks = []
            
    #         # Pad with zeros (for 2 hands with 21 landmarks each)
    #         features = [0] * (2 * 21 * 3)
    #         # If using velocity features, pad those too
    #         features.extend([0] * (2 * 21 * 3))
        
    #     # Extract relevant upper body pose features
    #     if pose_results.pose_landmarks:
    #         # Extract upper body landmarks (shoulders, elbows, wrists)
    #         upper_body_indices = [
    #             self.mp_pose.PoseLandmark.LEFT_SHOULDER,
    #             self.mp_pose.PoseLandmark.RIGHT_SHOULDER,
    #             self.mp_pose.PoseLandmark.LEFT_ELBOW,
    #             self.mp_pose.PoseLandmark.RIGHT_ELBOW,
    #             self.mp_pose.PoseLandmark.LEFT_WRIST,
    #             self.mp_pose.PoseLandmark.RIGHT_WRIST,
    #             self.mp_pose.PoseLandmark.NOSE  # Face position for context
    #         ]
            
    #         for idx in upper_body_indices:
    #             landmark = pose_results.pose_landmarks.landmark[idx]
    #             features.extend([landmark.x, landmark.y, landmark.z])
    #     else:
    #         # No pose detected, pad with zeros (7 landmarks with x,y,z)
    #         features.extend([0] * (7 * 3))
        
    #     # Extract additional image processing features
    #     image_features, _ = self.image_processor.process_frame(image)
    #     features.extend(image_features)
        
    #     return features
    
    def extract_features(self, image):
        """Extract MediaPipe landmarks and advanced image features"""
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Process hands with MediaPipe
        hand_results = self.hands.process(image_rgb)
        
        # Process pose with MediaPipe
        pose_results = self.pose.process(image_rgb)
        
        # Initialize feature list
        features = []
        
        # Extract MediaPipe hand features
        if hand_results.multi_hand_landmarks:
            # Get handedness (left or right hand)
            handedness = []
            for hand_idx, hand_info in enumerate(hand_results.multi_handedness):
                handedness.append(hand_info.classification[0].label)
            
            # Can handle up to 2 hands
            num_hands = min(len(hand_results.multi_hand_landmarks), 2)
            
            # Sort hands to ensure consistent order (left then right)
            hands_sorted = []
            if num_hands == 2:
                # If both hands present, order them left then right
                for hand_label in ["Left", "Right"]:
                    for idx, label in enumerate(handedness):
                        if label == hand_label:
                            hands_sorted.append(hand_results.multi_hand_landmarks[idx])
            else:
                # If only one hand, just use it
                hands_sorted = hand_results.multi_hand_landmarks
            
            # Extract features from each hand
            for hand_idx, hand_landmarks in enumerate(hands_sorted):
                # For each hand landmark
                for i, landmark in enumerate(hand_landmarks.landmark):
                    features.extend([landmark.x, landmark.y, landmark.z])
                
                # Add hand velocity features (if needed for dynamic signs)
                if hasattr(self, 'prev_landmarks') and hand_idx < len(self.prev_landmarks):
                    prev_hand = self.prev_landmarks[hand_idx]
                    for i, landmark in enumerate(hand_landmarks.landmark):
                        if i < len(prev_hand):
                            # Calculate movement from previous frame
                            dx = landmark.x - prev_hand[i][0]
                            dy = landmark.y - prev_hand[i][1]
                            dz = landmark.z - prev_hand[i][2]
                            features.extend([dx, dy, dz])
                        else:
                            features.extend([0, 0, 0])  # Padding
            
            # Store current landmarks for next frame velocity calculation
            self.prev_landmarks = []
            for hand_landmarks in hands_sorted:
                hand_data = []
                for landmark in hand_landmarks.landmark:
                    hand_data.append((landmark.x, landmark.y, landmark.z))
                self.prev_landmarks.append(hand_data)
            
            # Pad features if only one hand detected
            if num_hands == 1:
                # Add zeros for the missing hand (assuming 21 landmarks per hand)
                features.extend([0] * (21 * 3))
                # If we're using velocity features, pad those too
                if hasattr(self, 'prev_landmarks'):
                    features.extend([0] * (21 * 3))
        else:
            # No hands detected
            # Reset previous landmarks
            if hasattr(self, 'prev_landmarks'):
                self.prev_landmarks = []
            
            # Pad with zeros (for 2 hands with 21 landmarks each)
            features = [0] * (2 * 21 * 3)
            # If using velocity features, pad those too
            features.extend([0] * (2 * 21 * 3))
        
        # Extract relevant upper body pose features
        if pose_results.pose_landmarks:
            # Extract upper body landmarks (shoulders, elbows, wrists)
            upper_body_indices = [
                self.mp_pose.PoseLandmark.LEFT_SHOULDER,
                self.mp_pose.PoseLandmark.RIGHT_SHOULDER,
                self.mp_pose.PoseLandmark.LEFT_ELBOW,
                self.mp_pose.PoseLandmark.RIGHT_ELBOW,
                self.mp_pose.PoseLandmark.LEFT_WRIST,
                self.mp_pose.PoseLandmark.RIGHT_WRIST,
                self.mp_pose.PoseLandmark.NOSE  # Face position for context
            ]
            
            for idx in upper_body_indices:
                landmark = pose_results.pose_landmarks.landmark[idx]
                features.extend([landmark.x, landmark.y, landmark.z])
        else:
            # No pose detected, pad with zeros (7 landmarks with x,y,z)
            features.extend([0] * (7 * 3))
        
        try:
            # Extract additional image processing features
            image_features, _ = self.image_processor.process_frame(image)
            features.extend(image_features)
        except Exception as e:
            print(f"Error processing image features: {e}")
            # Add default values if image processing fails
            features.extend([0] * 13)  # Assuming 13 image features
        
        return features

        # def collect_training_data(self, num_samples=50, sequence_length=30):
        #     """Collect training data for dynamic sign recognition"""
        #     X = []  # Features
        #     y = []  # Labels
            
        #     cap = cv2.VideoCapture(0)
            
        #     # Initialize sequence buffer for temporal features
        #     self.prev_landmarks = []
            
        #     for sign_id, sign_name in self.signs.items():
        #         print(f"\n{'='*40}")
        #         print(f"Prepare to capture sign: {sign_name}")
        #         print(f"{'='*40}")
        #         print("For this sign, perform the complete gesture.")
        #         print("Press 's' when you're ready to start capturing.")
                
        #         while True:
        #             ret, frame = cap.read()
        #             if not ret:
        #                 continue
                    
        #             # Flip the image horizontally for a more intuitive mirror view
        #             frame = cv2.flip(frame, 1)
                    
        #             # Display instruction
        #             cv2.putText(frame, f"Prepare for sign: {sign_name}", (50, 50), 
        #                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    
        #             cv2.imshow("ASL Data Collection", frame)
        #             key = cv2.waitKey(1)
                    
        #             if key == ord('s'):
        #                 break
        #             elif key == ord('q'):
        #                 cap.release()
        #                 cv2.destroyAllWindows()
        #                 return np.array(X), np.array(y)
                
        #         # Capture multiple samples
        #         sample_count = 0
        #         while sample_count < num_samples:
        #             print(f"\nCapturing sample {sample_count+1}/{num_samples} for '{sign_name}'")
        #             print("Perform the sign when you see 'RECORDING' on screen")
                    
        #             # Allow user to prepare
        #             for i in range(3, 0, -1):
        #                 ret, frame = cap.read()
        #                 if not ret:
        #                     continue
                        
        #                 frame = cv2.flip(frame, 1)  # Mirror image
        #                 cv2.putText(frame, f"Starting in {i}...", (50, 50), 
        #                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        #                 cv2.imshow("ASL Data Collection", frame)
        #                 cv2.waitKey(1000)  # 1 second countdown
                    
        #             # Reset image processor
        #             self.image_processor = ImageProcessor()
                    
        #             # Capture sequence
        #             sequence_features = []
        #             for frame_idx in range(sequence_length):
        #                 ret, frame = cap.read()
        #                 if not ret:
        #                     continue
                        
        #                 frame = cv2.flip(frame, 1)  # Mirror image
                        
        #                 # Extract features
        #                 features = self.extract_features(frame)
        #                 sequence_features.append(features)
                        
        #                 # Get visualizations
        #                 _, visualization = self.image_processor.process_frame(frame)
                        
        #                 # Display information
        #                 display_frame = frame.copy()
        #                 cv2.putText(display_frame, f"RECORDING: {frame_idx+1}/{sequence_length}", 
        #                            (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                        
        #                 # Display hand landmarks
        #                 image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        #                 hand_results = self.hands.process(image_rgb)
        #                 if hand_results.multi_hand_landmarks:
        #                     for hand_landmarks in hand_results.multi_hand_landmarks:
        #                         self.mp_drawing.draw_landmarks(
        #                             display_frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS,
        #                             self.mp_drawing_styles.get_default_hand_landmarks_style(),
        #                             self.mp_drawing_styles.get_default_hand_connections_style())
                        
        #                 # Display pose landmarks
        #                 pose_results = self.pose.process(image_rgb)
        #                 if pose_results.pose_landmarks:
        #                     self.mp_drawing.draw_landmarks(
        #                         display_frame, pose_results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS,
        #                         landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style())
                        
        #                 # Show visualization if available
        #                 if visualization is not None:
        #                     # Resize for display
        #                     scale = 0.5
        #                     vis_resized = cv2.resize(visualization, (0, 0), fx=scale, fy=scale)
        #                     cv2.imshow("Processing Visualization", vis_resized)
                        
        #                 cv2.imshow("ASL Data Collection", display_frame)
        #                 cv2.waitKey(30)  # ~30fps
                    
        #             # Process this sequence
        #             expected_length = 30
        #             if len(sequence_features) == sequence_length:
        #                 # For now, we'll use a simple approach: average the features across the sequence
        #                 for i, f in enumerate(sequence_features):
        #                     print(f"Feature {i} shape: {np.shape(f)}")
        #                 sequence_features = [f for f in sequence_features if len(f) == expected_length]
        #                 if len(sequence_features) == 0:
        #                     print("No valid features captured!")
        #                     continue
        #                 avg_features = np.mean(sequence_features, axis=0).tolist()
        #                 X.append(avg_features)
        #                 y.append(sign_id)
        #                 sample_count += 1
                        
        #                 print(f"Sample {sample_count}/{num_samples} captured!")
        #             else:
        #                 print("Failed to capture complete sequence. Trying again...")
                    
        #             # Wait before next capture
        #             for i in range(2, 0, -1):
        #                 ret, frame = cap.read()
        #                 if not ret:
        #                     continue
                        
        #                 frame = cv2.flip(frame, 1)
        #                 cv2.putText(frame, f"Next capture in {i}...", (50, 50), 
        #                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        #                 cv2.imshow("ASL Data Collection", frame)
        #                 cv2.waitKey(1000)
            
        #     cap.release()
        #     cv2.destroyAllWindows()
            
        #     return np.array(X), np.array(y)
    def collect_training_data(self, num_samples=10, sequence_length=30):
    # """Collect training data for dynamic sign recognition"""
        X = []  # Features
        y = []  # Labels
        
        cap = cv2.VideoCapture(0)
        
        # Initialize sequence buffer for temporal features
        self.prev_landmarks = []
        
        for sign_id, sign_name in self.signs.items():
            print(f"\n{'='*40}")
            print(f"Prepare to capture sign: {sign_name}")
            print(f"{'='*40}")
            print("For this sign, perform the complete gesture.")
            print("Press 's' when you're ready to start capturing.")
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    continue
                
                # Flip the image horizontally for a more intuitive mirror view
                frame = cv2.flip(frame, 1)
                
                # Display instruction
                cv2.putText(frame, f"Prepare for sign: {sign_name}", (50, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                cv2.imshow("ASL Data Collection", frame)
                key = cv2.waitKey(1)
                
                if key == ord('s'):
                    break
                elif key == ord('q'):
                    cap.release()
                    cv2.destroyAllWindows()
                    return np.array(X), np.array(y)
            
            # Capture multiple samples
            sample_count = 0
            while sample_count < num_samples:
                print(f"\nCapturing sample {sample_count+1}/{num_samples} for '{sign_name}'")
                print("Perform the sign when you see 'RECORDING' on screen")
                
                # Allow user to prepare
                for i in range(3, 0, -1):
                    ret, frame = cap.read()
                    if not ret:
                        continue
                    
                    frame = cv2.flip(frame, 1)  # Mirror image
                    cv2.putText(frame, f"Starting in {i}...", (50, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    cv2.imshow("ASL Data Collection", frame)
                    cv2.waitKey(1000)  # 1 second countdown
                
                # Reset image processor
                self.image_processor = ImageProcessor()
                
                # Capture sequence
                sequence_features = []
                feature_lengths = []  # Track feature lengths for debugging
                
                for frame_idx in range(sequence_length):
                    ret, frame = cap.read()
                    if not ret:
                        continue
                    
                    frame = cv2.flip(frame, 1)  # Mirror image
                    
                    # Extract features
                    features = self.extract_features(frame)
                    if features:  # Check if features were extracted
                        sequence_features.append(features)
                        feature_lengths.append(len(features))
                    
                    # Get visualizations
                    _, visualization = self.image_processor.process_frame(frame)
                    
                    # Display information
                    display_frame = frame.copy()
                    cv2.putText(display_frame, f"RECORDING: {frame_idx+1}/{sequence_length}", 
                            (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    
                    # Display hand landmarks
                    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    hand_results = self.hands.process(image_rgb)
                    if hand_results.multi_hand_landmarks:
                        for hand_landmarks in hand_results.multi_hand_landmarks:
                            self.mp_drawing.draw_landmarks(
                                display_frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS,
                                self.mp_drawing_styles.get_default_hand_landmarks_style(),
                                self.mp_drawing_styles.get_default_hand_connections_style())
                    
                    # Display pose landmarks
                    pose_results = self.pose.process(image_rgb)
                    if pose_results.pose_landmarks:
                        self.mp_drawing.draw_landmarks(
                            display_frame, pose_results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS,
                            landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style())
                    
                    # Show visualization if available
                    if visualization is not None:
                        # Resize for display
                        scale = 0.5
                        vis_resized = cv2.resize(visualization, (0, 0), fx=scale, fy=scale)
                        cv2.imshow("Processing Visualization", vis_resized)
                    
                    cv2.imshow("ASL Data Collection", display_frame)
                    cv2.waitKey(30)  # ~30fps
                
                # Process this sequence
                if len(sequence_features) > 0:
                    # Print feature length statistics for debugging
                    print(f"Feature lengths: min={min(feature_lengths)}, max={max(feature_lengths)}")
                    
                    # Find the most common feature length
                    common_length = Counter(feature_lengths).most_common(1)[0][0]
                    print(f"Most common feature length: {common_length}")
                    
                    # Use only features with the common length
                    valid_features = [f for f in sequence_features if len(f) == common_length]
                    
                    if len(valid_features) >= sequence_length * 0.8:  # At least 80% valid frames
                        # Average the features with the common length
                        avg_features = np.mean(valid_features, axis=0).tolist()
                        X.append(avg_features)
                        y.append(sign_id)
                        sample_count += 1
                        
                        print(f"Sample {sample_count}/{num_samples} captured! Used {len(valid_features)}/{len(sequence_features)} frames.")
                    else:
                        print(f"Not enough valid frames: {len(valid_features)}/{len(sequence_features)}. Trying again...")
                else:
                    print("No features captured! Trying again...")
                
                # Wait before next capture
                for i in range(2, 0, -1):
                    ret, frame = cap.read()
                    if not ret:
                        continue
                    
                    frame = cv2.flip(frame, 1)
                    cv2.putText(frame, f"Next capture in {i}...", (50, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    cv2.imshow("ASL Data Collection", frame)
                    cv2.waitKey(1000)
        
        cap.release()
        cv2.destroyAllWindows()
        
        return np.array(X), np.array(y)

        # def train_model(self):
        #     """Train the ASL sign detection model"""
        #     print("\n===== Starting data collection for training =====")
        #     X, y = self.collect_training_data()
            
        #     if len(X) == 0:
        #         print("No training data collected! Exiting training.")
        #         return False
            
        #     print(f"\nCollected {len(X)} training samples across {len(set(y))} signs.")
            
        #     # Split data into training and testing sets
        #     X_train, X_test, y_train, y_test = train_test_split(
        #         X, y, test_size=0.2, random_state=42, stratify=y)
            
        #     print(f"Training set: {len(X_train)} samples")
        #     print(f"Testing set: {len(X_test)} samples")
            
        #     # Train Random Forest classifier
        #     print("\nTraining Random Forest classifier...")
        #     self.model = RandomForestClassifier(
        #         n_estimators=100, 
        #         max_depth=20,
        #         min_samples_split=5,
        #         random_state=42
        #     )
            
        #     # Start training
        #     start_time = time.time()
        #     self.model.fit(X_train, y_train)
        #     training_time = time.time() - start_time
            
        #     print(f"Training completed in {training_time:.2f} seconds.")
            
        #     # Evaluate on test set
        #     y_pred = self.model.predict(X_test)
        #     accuracy = accuracy_score(y_test, y_pred)
        #     print(f"Test accuracy: {accuracy * 100:.2f}%")
            
        #     # Save model
        #     self.save_model()
        #     return True
    def train_model(self):
        """Train the ASL sign detection model"""
        print("\n===== Starting data collection for training =====")
        X, y = self.collect_training_data()
        
        if len(X) == 0:
            print("No training data collected! Exiting training.")
            return False
        
        print(f"\nCollected {len(X)} training samples across {len(set(y))} signs.")
        
        # Split data into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y)
        
        print(f"Training set: {len(X_train)} samples")
        print(f"Testing set: {len(X_test)} samples")
        
        # Train Random Forest classifier
        print("\nTraining Random Forest classifier...")
        self.model = RandomForestClassifier(
            n_estimators=100, 
            max_depth=20,
            min_samples_split=5,
            random_state=42
        )
        
        # Start training
        start_time = time.time()
        self.model.fit(X_train, y_train)
        training_time = time.time() - start_time
        
        print(f"Training completed in {training_time:.2f} seconds.")
        
        # Evaluate on test set
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Test accuracy: {accuracy * 100:.2f}%")
        
        # Save model
        self.save_model()
        return True
    
    
    def save_model(self):
        """Save trained model to file"""
        if self.model is not None:
            with open(self.model_path, 'wb') as file:
                pickle.dump(self.model, file)
            print(f"Model saved to {self.model_path}")
        else:
            print("No model to save!")
    
    def load_model(self):
        """Load trained model from file"""
        try:
            with open(self.model_path, 'rb') as file:
                self.model = pickle.load(file)
            print(f"Model loaded from {self.model_path}")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            self.model = None
            return False
    
    def predict_sign(self, features):
        """Predict ASL sign from features"""
        if self.model is None:
            print("No model loaded! Please train or load a model first.")
            return None
        
        # Reshape features if needed
        features = np.array(features).reshape(1, -1)
        
        # Make prediction
        prediction = self.model.predict(features)[0]
        
        # Get sign name
        sign_name = self.signs.get(prediction, "Unknown")
        
        return prediction, sign_name
    
    def predict_from_frame(self, frame):
        """Predict ASL sign from a single frame"""
        # Extract features
        features = self.extract_features(frame)
        
        # Make prediction
        return self.predict_sign(features)
    
    def run_detection(self, sequence_length=10, confidence_threshold=0.7):
        """Run real-time ASL sign detection"""
        if self.model is None:
            print("No model loaded! Please train or load a model first.")
            return
        
        print("\n===== Starting ASL Sign Detection =====")
        print("Press 'q' to quit")
        
        cap = cv2.VideoCapture(0)
        
        # Initialize sequence buffer for predictions
        prediction_buffer = deque(maxlen=sequence_length)  
        last_prediction = None
        prediction_confidence = 0
        last_prediction_time = time.time() - 3  # To ensure first prediction can happen immediately
        cooldown_period = 2  # Seconds to wait before making a new prediction
        
        # Reset image processor
        self.image_processor = ImageProcessor()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            
            # Flip the image horizontally for a more intuitive mirror view
            frame = cv2.flip(frame, 1)
            
            # Copy frame for display
            display_frame = frame.copy()
            
            # Extract features and predict
            features = self.extract_features(frame)
            prediction, sign_name = self.predict_sign(features)
            
            # Add prediction to buffer
            prediction_buffer.append(prediction)
            
            # Get majority vote from buffer
            if len(prediction_buffer) == sequence_length:
                # Count predictions
                prediction_counts = Counter(prediction_buffer)
                most_common = prediction_counts.most_common(1)[0]
                current_prediction = most_common[0]
                current_confidence = most_common[1] / sequence_length
                
                # Check if we should update the prediction
                current_time = time.time()
                if (current_confidence >= confidence_threshold and 
                    (last_prediction != current_prediction or
                    current_time - last_prediction_time >= cooldown_period)):
                    
                    last_prediction = current_prediction
                    last_prediction_time = current_time
                    prediction_confidence = current_confidence
            
            # Display hand landmarks
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hand_results = self.hands.process(image_rgb)
            if hand_results.multi_hand_landmarks:
                for hand_landmarks in hand_results.multi_hand_landmarks:
                    self.mp_drawing.draw_landmarks(
                        display_frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS,
                        self.mp_drawing_styles.get_default_hand_landmarks_style(),
                        self.mp_drawing_styles.get_default_hand_connections_style())
            
            # Display pose landmarks
            pose_results = self.pose.process(image_rgb)
            if pose_results.pose_landmarks:
                self.mp_drawing.draw_landmarks(
                    display_frame, pose_results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style())
            
            # Get visualizations
            _, visualization = self.image_processor.process_frame(frame)
            
            # Display prediction
            if last_prediction is not None:
                sign_name = self.signs.get(last_prediction, "Unknown")
                cv2.putText(display_frame, f"Sign: {sign_name}", (50, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(display_frame, f"Confidence: {prediction_confidence:.2f}", (50, 90), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            else:
                cv2.putText(display_frame, "Detecting...", (50, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Show visualization if available
            if visualization is not None:
                # Resize for display
                scale = 0.5
                vis_resized = cv2.resize(visualization, (0, 0), fx=scale, fy=scale)
                cv2.imshow("Processing Visualization", vis_resized)
            
            cv2.imshow("ASL Sign Detection", display_frame)
            
            # Check for exit
            key = cv2.waitKey(1)
            if key == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()

def main():
    # Create ASL sign detector
    detector = EnhancedASLSignDetector()
    
    # Check if model exists
    if detector.model is None:
        print("\n=== No model found. Options: ===")
        print("1: Train new model")
        print("2: Exit")
        
        choice = input("Enter choice (1-2): ")
        
        if choice == "1":
            detector.train_model()
        else:
            print("Exiting program.")
            return
    
    # Run detection
    detector.run_detection()

if __name__ == "__main__":
    main()