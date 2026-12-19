# AI-Based-Anti-spoofing-face-recognition
# Face Anti-Spoofing System

A Python-based Computer Vision and Machine Learning project that checks whether a face shown to a webcam is real or a spoof using facial texture analysis and eye-blink verification.

## Project Overview

The system collects face images from four categories: real, photo, video, and mask. It extracts texture features from detected face regions and trains an SVM classifier to distinguish real faces from spoof samples.

During live detection, the system combines texture classification with eye-blink verification to display the result through a webcam interface.

## Technologies Used

- **Python** – Main programming language
- **Computer Vision & Image Processing:** OpenCV, Haar Cascade
- **Feature Extraction:** Local Binary Patterns (LBP), Scikit-image
- **Facial Landmark Detection:** MediaPipe Face Mesh
- **Machine Learning:** Scikit-learn, Support Vector Machine (SVM)
- **Numerical Computing:** NumPy
- **Model Saving and Loading:** Joblib

## Implemented Functionality

- Live dataset collection through a webcam for real, photo, video, and mask categories.
- Automatic creation of training and validation dataset folders.
- Face detection and image processing using OpenCV.
- LBP texture feature extraction from YCrCb and HSV color spaces.
- Laplacian variance calculation as an additional image feature.
- SVM model training to classify samples as real or spoof.
- Model evaluation using validation accuracy, confusion matrix, FAR, and FRR.
- Eye-blink detection using MediaPipe Face Mesh and Eye Aspect Ratio (EAR).
- Live anti-spoofing verification using texture classification and blink detection.

## Project Workflow

### 1. Live Dataset Collection

The dataset is collected directly through the webcam when the collection command is executed. No pre-existing dataset is required.

The application provides instructions for collecting samples from four categories:

- Real face
- Printed photo
- Video replay
- Paper mask

Captured face images are automatically saved into separate training and validation folders.

### 2. Model Training

The collected images are processed to extract texture features. An SVM classifier is trained using the training dataset and evaluated using the validation dataset.

### 3. Live Anti-Spoofing Detection

The trained model is loaded to classify face texture through the webcam. MediaPipe Face Mesh is used to detect eye blinks, providing an additional liveness check.

The application displays the verification result in real time.

## Installation

Install the required dependencies:

```bash
pip install opencv-python numpy scikit-image scikit-learn joblib mediapipe
```

**Note:** Use Python 3.10 or 3.11 for MediaPipe compatibility.

## How to Run

**Step 1 – Collect Dataset**

```bash
python app.py collect
```

Follow the on-screen instructions and press `SPACE` to start each collection session.

**Step 2 – Train the Model**

```bash
python app.py train
```

The trained model is saved as `texture_model.pkl`.

**Step 3 – Run Live Detection**

```bash
python app.py live
```

The webcam window displays the anti-spoofing verification result. Press `q` to exit.

## Evaluation Metrics

The training process reports:

- Validation Accuracy
- Confusion Matrix
- False Acceptance Rate (FAR)
- False Rejection Rate (FRR)
- Per-category accuracy

## Note

This project performs face anti-spoofing, not face identity recognition. Its classification is based on the collected dataset and texture features, while eye-blink detection provides an additional liveness check.
