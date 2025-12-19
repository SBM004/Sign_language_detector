"""Training script for Sign Language Detection Model"""
import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from main import EnhancedASLSignDetector


def main():
    """Main training function"""
    print("=" * 60)
    print("Sign Language Detector - Model Training")
    print("=" * 60)
    
    detector = EnhancedASLSignDetector()
    
    if detector.model is not None:
        print("\nModel already exists!")
        print("Options:")
        print("1: Retrain model (will overwrite existing model)")
        print("2: Exit")
        
        choice = input("\nEnter choice (1-2): ")
        
        if choice != "1":
            print("Exiting...")
            return
    
    print("\n" + "=" * 60)
    print("Starting Training Process")
    print("=" * 60)
    print("\nYou will be asked to perform each sign multiple times.")
    print("Make sure you have good lighting and a clear background.")
    print("\nPress Enter to continue...")
    input()
    
    # Train the model
    detector.train_model()
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print("\nModel has been saved to: enhanced_asl_signs_model.pkl")
    print("You can now run the API server with: python backend/app.py")


if __name__ == "__main__":
    main()
