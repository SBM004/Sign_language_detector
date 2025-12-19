# Installation Guide

## Prerequisites

- Python 3.12 or higher
- Node.js 18 or higher  
- Webcam
- Git

## Step-by-Step Installation

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/sign-language-detector.git
cd sign-language-detector
```

### 2. Set Up Python Environment

**Windows:**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS/Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Python Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Install Development Tools (Optional)

```bash
pip install -e ".[dev]"
```

### 5. Configure Environment

```bash
cp .env.example .env
```

Edit `.env` with your preferred settings.

### 6. Install Frontend Dependencies

```bash
cd frontend
npm install
cd ..
```

### 7. Train the Model

```bash
python scripts/train.py
```

Follow the on-screen instructions to collect training data.

### 8. Run the Application

**Terminal 1 - Backend:**
```bash
python backend/app.py
```

**Terminal 2 - Frontend:**
```bash
cd frontend
npm run dev
```

### 9. Open in Browser

Navigate to: http://localhost:5173

## Troubleshooting

### Python version issues
Ensure you're using Python 3.12 or higher:
```bash
python --version
```

### MediaPipe compatibility
If you encounter MediaPipe errors, try:
```bash
pip install --upgrade mediapipe==0.10.14
```

### Port already in use
Change the port in `.env`:
```env
FLASK_PORT=5001
```

### Camera access denied
Make sure your browser has permission to access the webcam.

## Docker Installation (Alternative)

Coming soon!

## Verification

Test the installation:
```bash
pytest tests/
```

All tests should pass.
