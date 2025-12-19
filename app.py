from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import base64
import pickle
import os
from main import EnhancedASLSignDetector

app = Flask(__name__)
CORS(app)  # Enable CORS for React frontend

# Initialize the detector
detector = EnhancedASLSignDetector()

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'ok',
        'model_loaded': detector.model is not None
    })

@app.route('/detect', methods=['POST'])
def detect_sign():
    """Detect sign language from base64 encoded image"""
    try:
        data = request.get_json()
        
        if 'image' not in data:
            return jsonify({'error': 'No image provided'}), 400
        
        # Decode base64 image
        image_data = data['image'].split(',')[1] if ',' in data['image'] else data['image']
        image_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            return jsonify({'error': 'Invalid image data'}), 400
        
        # Check if model exists
        if detector.model is None:
            return jsonify({
                'error': 'Model not trained',
                'message': 'Please train the model first by running main.py'
            }), 503
        
        # Predict sign
        result = detector.predict_from_frame(frame)
        
        # Handle the result - it could be a tuple (prediction_id, sign_name) or just a value
        if result is None:
            prediction = 'No hand detected'
        elif isinstance(result, tuple) and len(result) == 2:
            # Extract just the sign name from tuple
            _, sign_name = result
            prediction = sign_name if sign_name else 'Unknown'
        else:
            # Convert any other type to string
            prediction = str(result)
        
        return jsonify({
            'prediction': prediction,
            'model_loaded': True
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/train', methods=['POST'])
def train_model():
    """Train the model (this would be a long-running task)"""
    try:
        detector.train_model()
        return jsonify({
            'status': 'success',
            'message': 'Model trained successfully'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000, host='0.0.0.0')
