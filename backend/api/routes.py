"""Flask API routes for Sign Language Detection"""
from flask import request, jsonify
import cv2
import numpy as np
import base64


def register_routes(app, detector):
    """Register API routes with the Flask app"""
    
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
                    'message': 'Please train the model first by running scripts/train.py'
                }), 503
            
            # Predict sign
            result = detector.predict_from_frame(frame)
            
            # Handle the result
            if result is None:
                prediction = 'No hand detected'
            elif isinstance(result, tuple) and len(result) == 2:
                _, sign_name = result
                prediction = sign_name if sign_name else 'Unknown'
            else:
                prediction = str(result)
            
            return jsonify({
                'prediction': prediction,
                'model_loaded': True
            })
            
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    
    @app.route('/signs', methods=['GET'])
    def get_signs():
        """Get list of supported signs"""
        return jsonify({
            'signs': list(detector.signs.values())
        })
