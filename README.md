# 🤟 Sign Language Detector

A real-time American Sign Language (ASL) detection system using computer vision and machine learning. Built with Python, MediaPipe, and React.

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.12-blue.svg)
![React](https://img.shields.io/badge/react-19.0.0-blue.svg)

## ✨ Features

- **Real-time Detection**: Detect ASL signs from webcam feed
- **Machine Learning**: Random Forest classifier trained on hand landmarks
- **Modern UI**: React-based frontend with Human-Centered Design principles
- **REST API**: Flask backend for easy integration
- **Modular Architecture**: Clean, maintainable codebase

## 🏗️ Project Structure

```
sign-language-detector/
├── backend/
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py          # Flask API endpoints
│   ├── models/
│   │   ├── __init__.py
│   │   └── detector.py        # ASL detector class
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── image_processor.py # Image processing utilities
│   │   └── config.py          # Configuration management
│   └── app.py                 # Flask application
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   └── main.jsx
│   └── package.json
├── models/                    # Trained model files (.gitignored)
├── scripts/
│   ├── train.py              # Model training script
│   └── collect_data.py       # Data collection script
├── tests/
│   └── test_detector.py
├── .env.example              # Environment variables template
├── .gitignore
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### Prerequisites

- Python 3.12+
- Node.js 18+
- Webcam

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/sign-language-detector.git
cd sign-language-detector
```

2. **Set up Python virtual environment**
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. **Install Python dependencies**
```bash
pip install -r requirements.txt
```

4. **Install frontend dependencies**
```bash
cd frontend
npm install
cd ..
```

5. **Configure environment variables**
```bash
cp .env.example .env
# Edit .env with your configuration
```

### Training the Model

Before running the application, you need to train the model:

```bash
python scripts/train.py
```

Follow the on-screen instructions to collect training data and train the model.

### Running the Application

1. **Start the Flask backend** (in one terminal):
```bash
python backend/app.py
```

2. **Start the React frontend** (in another terminal):
```bash
cd frontend
npm run dev
```

3. **Open your browser** to http://localhost:5173

## 🔧 Configuration

Create a `.env` file in the root directory:

```env
# Flask Configuration
FLASK_ENV=development
FLASK_HOST=0.0.0.0
FLASK_PORT=5000

# Model Configuration
MODEL_PATH=models/enhanced_asl_signs_model.pkl
MIN_DETECTION_CONFIDENCE=0.5
MIN_TRACKING_CONFIDENCE=0.5

# CORS Configuration
CORS_ORIGINS=http://localhost:5173
```

## 📡 API Endpoints

### Health Check
```http
GET /health
```

### Detect Sign
```http
POST /detect
Content-Type: application/json

{
  "image": "base64_encoded_image"
}
```

**Response:**
```json
{
  "prediction": "HELLO",
  "model_loaded": true
}
```

## 🧪 Testing

Run tests with pytest:

```bash
pytest tests/
```

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- MediaPipe for hand tracking
- scikit-learn for machine learning
- React and Vite for the frontend framework

## 📧 Contact

Project Link: [https://github.com/yourusername/sign-language-detector](https://github.com/yourusername/sign-language-detector)

