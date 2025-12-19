"""Configuration management for the Sign Language Detector"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Base directory
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Flask Configuration
FLASK_ENV = os.getenv('FLASK_ENV', 'development')
FLASK_HOST = os.getenv('FLASK_HOST', '0.0.0.0')
FLASK_PORT = int(os.getenv('FLASK_PORT', 5000))
FLASK_DEBUG = os.getenv('FLASK_DEBUG', 'True').lower() == 'true'

# Model Configuration
MODEL_PATH = os.getenv('MODEL_PATH', 'models/enhanced_asl_signs_model.pkl')
MODEL_PATH = BASE_DIR / MODEL_PATH
MIN_DETECTION_CONFIDENCE = float(os.getenv('MIN_DETECTION_CONFIDENCE', 0.5))
MIN_TRACKING_CONFIDENCE = float(os.getenv('MIN_TRACKING_CONFIDENCE', 0.5))

# CORS Configuration
CORS_ORIGINS = os.getenv('CORS_ORIGINS', 'http://localhost:5173').split(',')

# Feature Configuration
MAX_NUM_HANDS = int(os.getenv('MAX_NUM_HANDS', 2))
EXPECTED_FEATURE_LENGTH = int(os.getenv('EXPECTED_FEATURE_LENGTH', 286))
