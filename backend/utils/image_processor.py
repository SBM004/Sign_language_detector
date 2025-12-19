"""Image processing utilities for sign language detection"""
import cv2
import numpy as np
from collections import deque


class ImageProcessor:
    """Class for advanced image processing techniques"""
    
    def __init__(self):
        # For background subtraction
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=16, detectShadows=False
        )
        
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
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
        
        # Apply gaussian blur
        skin_mask = cv2.GaussianBlur(skin_mask, (5, 5), 0)
        
        # Apply mask to original frame
        result = cv2.bitwise_and(frame, frame, mask=skin_mask)
        return result
    
    def frame_difference(self, current_frame):
        """Calculate frame difference for motion detection"""
        gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        
        if self.prev_frame is None:
            self.prev_frame = gray
            return np.zeros_like(current_frame)
        
        # Calculate difference
        frame_delta = cv2.absdiff(self.prev_frame, gray)
        thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]
        
        # Dilate the threshold image
        thresh = cv2.dilate(thresh, None, iterations=2)
        
        # Update previous frame
        self.prev_frame = gray
        
        # Apply threshold as mask
        result = cv2.bitwise_and(current_frame, current_frame, mask=thresh)
        return result
    
    def enhance_contrast(self, frame):
        """Enhance frame contrast using CLAHE"""
        # Convert to LAB color space
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        # Merge channels
        lab = cv2.merge([l, a, b])
        
        # Convert back to BGR
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return enhanced
