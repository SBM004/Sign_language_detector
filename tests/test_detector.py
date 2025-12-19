"""Unit tests for Sign Language Detector"""
import pytest
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.models import SignLanguageDetector


class TestSignLanguageDetector:
    """Test cases for SignLanguageDetector"""
    
    def test_detector_initialization(self):
        """Test detector initialization"""
        detector = SignLanguageDetector()
        assert detector is not None
        assert detector.hands is not None
        assert detector.pose is not None
    
    def test_feature_extraction_shape(self):
        """Test that feature extraction returns correct shape"""
        detector = SignLanguageDetector()
        
        # Create a dummy image
        dummy_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        features = detector.extract_features(dummy_image)
        
        # Should return expected feature length
        assert len(features) == 286
    
    def test_signs_dictionary(self):
        """Test signs dictionary exists and has entries"""
        detector = SignLanguageDetector()
        assert detector.signs is not None
        assert len(detector.signs) > 0
        assert 0 in detector.signs
    
    def test_predict_without_model(self):
        """Test prediction without loaded model"""
        detector = SignLanguageDetector()
        detector.model = None
        
        features = [0] * 286
        result = detector.predict_sign(features)
        
        assert result is None


if __name__ == '__main__':
    pytest.main([__file__])
