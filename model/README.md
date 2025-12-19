# Models Directory

This directory contains trained machine learning models (.pkl files).

**Note:** Model files are excluded from version control via `.gitignore` for security and size reasons.

## Expected Files

- `enhanced_asl_signs_model.pkl` - Trained Random Forest classifier for ASL sign detection

## Training

To train a new model, run:

```bash
python scripts/train.py
```

## Model Security

⚠️ **Important:** Only load model files from trusted sources. Pickle files can execute arbitrary code when loaded.
