Deepfake Detection — Image & Video Analyzer

An AI-powered computer vision project designed to detect potentially manipulated faces in images and videos using pre-trained deep learning models.

Project Information

* Organisation: Tinkering Lab, IIT Roorkee
* Program: Winter Project 2026
* Vertical: Software — AI / Computer Vision
* Duration: 4 Weeks
* Status: Under Development

Project Objective

Develop an end-to-end web application that analyzes images and short videos, automatically extracts faces, and predicts whether the detected faces are potentially real or AI-manipulated.

Planned Features

* Image upload and analysis
* Video upload and analysis
* Automatic face detection
* Face extraction and cropping
* Pre-trained deepfake classification
* Model confidence scores
* Video frame extraction and sampling
* Frame-wise prediction visualization
* Model performance evaluation
* Interactive Streamlit dashboard
* Cloud deployment

Technology Stack

Category	Technologies
Programming	Python
Computer Vision	OpenCV, MediaPipe, Pillow
Deep Learning	PyTorch, Torchvision
Pre-trained Models	HuggingFace Transformers
Web Application	Streamlit
Data Processing	NumPy, Pandas
Evaluation	Scikit-learn, Matplotlib
Development	VS Code, Conda
Hardware Acceleration	Apple MPS, CPU
Version Control	Git, GitHub

Proposed System Architecture

Image / Video Upload
         |
         v
Input Validation
         |
         v
Image Processing / Video Frame Extraction
         |
         v
Automatic Face Detection
         |
         v
Face Cropping and Preprocessing
         |
         v
Pre-trained Deepfake Classification Model
         |
         v
Prediction and Confidence Scores
         |
         v
Result Aggregation and Visualization
         |
         v
Streamlit Dashboard

Development Roadmap

Week 1 — Computer Vision Foundations

* Development environment setup
* Required library installation
* Apple MPS acceleration testing
* Environment verification
* Project structure initialization
* GitHub repository setup
* Image processing fundamentals
* Video frame extraction
* Face detection and cropping

Week 2 — Image Detection MVP

* Pre-trained model selection
* Image preprocessing
* Deepfake model inference
* Streamlit image analyzer

Week 3 — Video Analysis and Evaluation

* Video analysis pipeline
* Frame-wise predictions
* Confidence aggregation
* Benchmark dataset testing
* Performance evaluation

Week 4 — Deployment and Documentation

* User interface improvements
* Error handling
* Performance optimization
* Cloud deployment
* Final documentation
* Demonstration video

Local Environment Setup

The project is currently being developed using Python 3.11 on Apple Silicon.

git clone https://github.com/prshnt-4/Deepfake-Detection.git
cd Deepfake-Detection
conda create -n deepfake python=3.11 -y
conda activate deepfake
python -m pip install -r requirements.txt

Environment Verification

python tests/test_environment.py

A successful environment test should display:

BASIC ENVIRONMENT TEST PASSED

Model Evaluation

Model evaluation results will be added after benchmark testing.

Planned evaluation metrics:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion matrix
* Inference time

Responsible Use

This project is intended for educational and research purposes.

Model predictions and confidence scores do not constitute definitive evidence that an image or video has been manipulated. Predictions may contain false positives and false negatives.

Results should be interpreted alongside independent verification and additional evidence.

License

To be determined following model and dataset licensing review.