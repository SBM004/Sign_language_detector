# Migration Guide: From Old to New Structure

This guide helps you transition from the old monolithic structure to the new professional modular structure.

## What Changed?

### Old Structure
```
.
├── main.py (908 lines - monolithic)
├── app.py (Flask backend)
├── test.py
├── test2.py
├── model/
│   └── enhanced_asl_signs_model.pkl
└── Sign-language/ (frontend)
```

### New Structure
```
.
├── backend/
│   ├── __init__.py
│   ├── app.py (refactored application factory)
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py (Flask endpoints)
│   ├── models/
│   │   ├── __init__.py
│   │   └── detector.py (SignLanguageDetector class)
│   └── utils/
│       ├── __init__.py
│       ├── config.py (configuration management)
│       └── image_processor.py (ImageProcessor class)
├── models/
│   ├── README.md
│   └── enhanced_asl_signs_model.pkl
├── scripts/
│   ├── __init__.py
│   └── train.py (training script)
├── tests/
│   ├── __init__.py
│   └── test_detector.py (pytest unit tests)
├── Sign-language/ (frontend - unchanged)
├── .env.example (configuration template)
├── .gitignore (security-first exclusions)
├── README.md (professional documentation)
├── LICENSE (MIT)
├── CONTRIBUTING.md
├── SECURITY.md
├── CHANGELOG.md
├── INSTALL.md
├── setup.py
└── setup.cfg
```

## Step-by-Step Migration

### 1. Install New Dependencies
```bash
.venv\Scripts\python.exe -m pip install python-dotenv
```

### 2. Create Environment Configuration
Copy `.env.example` to `.env`:
```bash
copy .env.example .env
```

Edit `.env` and configure your settings:
```env
FLASK_ENV=development
FLASK_DEBUG=True
MODEL_PATH=models/enhanced_asl_signs_model.pkl
FEATURE_LENGTH=286
```

### 3. Run with New Structure

**Old Way:**
```bash
.venv\Scripts\python.exe app.py
```

**New Way:**
```bash
.venv\Scripts\python.exe backend/app.py
```

Or use it as a module:
```bash
.venv\Scripts\python.exe -m backend.app
```

### 4. Update Import Paths (if you have custom code)

**Old:**
```python
from main import SignLanguageDetector, ImageProcessor
```

**New:**
```python
from backend.models.detector import SignLanguageDetector
from backend.utils.image_processor import ImageProcessor
```

### 5. Frontend Integration

The frontend remains unchanged and continues to work with the new backend:
- Backend API: `http://127.0.0.1:5000`
- Frontend Dev Server: `http://localhost:5173`

No changes needed in the React app!

## Key Improvements

### 🔒 Security
- `.gitignore` now excludes sensitive files (`.pkl`, `.env`, secrets)
- Environment-based configuration (no hardcoded paths)
- Security policy defined in `SECURITY.md`

### 📦 Modularity
- **backend/api/**: Flask routes separated from logic
- **backend/models/**: ML model logic isolated
- **backend/utils/**: Reusable utilities
- **scripts/**: Training and utility scripts
- **tests/**: Comprehensive test suite

### 📚 Documentation
- **README.md**: Professional project overview
- **INSTALL.md**: Detailed installation guide
- **CONTRIBUTING.md**: Contribution guidelines
- **SECURITY.md**: Security reporting process
- **CHANGELOG.md**: Version history

### 🛠️ Development
- **setup.py**: Package distribution ready
- **setup.cfg**: Tool configurations (black, isort, flake8, pytest)
- **tests/**: Pytest-based unit tests
- **scripts/train.py**: Standalone training script

## Backward Compatibility

The old files (`main.py`, `app.py`) are still in the root directory for reference, but the new structure is recommended for production use.

### To Use Old Structure (Not Recommended)
```bash
.venv\Scripts\python.exe app.py
```

### To Use New Structure (Recommended)
```bash
.venv\Scripts\python.exe backend/app.py
```

## Testing

Run the test suite:
```bash
.venv\Scripts\python.exe -m pytest tests/ -v
```

## What to Delete (After Testing)

Once you've confirmed the new structure works:

1. **Old Files to Archive/Delete:**
   - `main.py` (code now in `backend/models/detector.py` and `backend/utils/`)
   - Old `app.py` in root (if you have one)
   - `test.py`, `test2.py` (replace with proper tests in `tests/`)

2. **Keep These:**
   - Everything in `backend/`
   - Everything in `models/`
   - Everything in `scripts/`
   - Everything in `tests/`
   - All documentation files (`.md` files)
   - Configuration files (`.env.example`, `.gitignore`, `setup.py`, `setup.cfg`)

## GitRoll & GitGuardian Compliance

### ✅ GitGuardian (Security)
- [x] No secrets in code
- [x] `.gitignore` excludes sensitive files
- [x] Environment variables for configuration
- [x] Security policy documented

### ✅ GitRoll (Code Quality)
- [x] Modular architecture
- [x] Clear separation of concerns
- [x] Comprehensive documentation
- [x] Test coverage
- [x] Professional structure
- [x] License included
- [x] Contribution guidelines

## Troubleshooting

### Issue: "No module named 'backend'"
**Solution:** Make sure you're running from the project root:
```bash
cd C:\Users\Joseph\Desktop\projects\Sign_language_detector
.venv\Scripts\python.exe backend/app.py
```

### Issue: "Model not found"
**Solution:** Ensure model path is correct in `.env`:
```env
MODEL_PATH=models/enhanced_asl_signs_model.pkl
```

Or use absolute path:
```env
MODEL_PATH=C:/Users/Joseph/Desktop/projects/Sign_language_detector/models/enhanced_asl_signs_model.pkl
```

### Issue: "Frontend can't connect to backend"
**Solution:** Ensure backend is running on port 5000:
```bash
.venv\Scripts\python.exe backend/app.py
```

Check the console output for:
```
 * Running on http://127.0.0.1:5000
```

## Next Steps

1. ✅ Test the new structure
2. ✅ Verify all endpoints work
3. ✅ Run test suite
4. ✅ Update documentation with your specific details
5. ✅ Remove old files
6. ✅ Commit to version control
7. ✅ Deploy!

## Support

If you encounter issues:
1. Check the `INSTALL.md` for detailed setup instructions
2. Review the `TROUBLESHOOTING` section in `README.md`
3. Create an issue in the repository
4. Check the security policy in `SECURITY.md` for security-related issues

---

**Migration Date:** December 19, 2025  
**Status:** ✅ Complete - Ready for Testing
