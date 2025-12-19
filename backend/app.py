"""Flask Application for Sign Language Detection API"""
from flask import Flask
from flask_cors import CORS
from backend.api import register_routes
from backend.models import SignLanguageDetector
from backend.utils import config


def create_app():
    """Application factory"""
    app = Flask(__name__)
    
    # Configure CORS
    CORS(app, origins=config.CORS_ORIGINS)
    
    # Initialize detector
    detector = SignLanguageDetector()
    
    # Register routes
    register_routes(app, detector)
    
    return app, detector


if __name__ == '__main__':
    app, detector = create_app()
    
    try:
        print(f"Starting Flask server on {config.FLASK_HOST}:{config.FLASK_PORT}")
        print(f"Model loaded: {detector.model is not None}")
        
        app.run(
            host=config.FLASK_HOST,
            port=config.FLASK_PORT,
            debug=config.FLASK_DEBUG
        )
    finally:
        detector.cleanup()
