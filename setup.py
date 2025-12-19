"""
Setup script for Sign Language Detector
"""
from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="sign-language-detector",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Real-time ASL sign language detection system",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/sign-language-detector",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.12",
    ],
    python_requires=">=3.12",
    install_requires=[
        "opencv-python>=4.12.0",
        "mediapipe==0.10.14",
        "numpy>=2.2.0",
        "scikit-learn>=1.8.0",
        "flask>=3.1.0",
        "flask-cors>=6.0.0",
        "python-dotenv>=1.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=8.0.0",
            "black>=24.0.0",
            "flake8>=7.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "train-model=scripts.train:main",
        ],
    },
)
