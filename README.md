# Face Anti-Spoofing System

A Computer Vision and Machine Learning-based project that distinguishes real faces from spoof attempts using facial texture analysis and eye-blink verification.

## Project Overview

This project uses a webcam to collect face samples, train a machine learning model, and perform live anti-spoofing detection.

The application collects its dataset during execution and supports four categories: real, photo, video, and face mask. It extracts texture features from detected face regions and trains an SVM classifier to distinguish real faces from spoof samples.

During live detection, texture-based classification is combined with eye-blink verification to provide an additional liveness check.

## Technologies Used

- **Programming Language:** Python
- **Computer Vision:** OpenCV, Haar Cascade
- **Image Processing & Feature Extraction:** Scikit-image, Local Binary Patterns (LBP)
- **Facial Landmark Detection:** MediaPipe Face Mesh
- **Machine Learning:** Scikit-learn, Support Vector Machine (SVM)
- **Numerical Computing:** NumPy
- **Model Saving and Loading:** Joblib

## Features

- Live dataset collection through a webcam.
- Supports real face, photo, video, and face-mask categories.
- Automatically creates training and validation dataset folders.
- Detects faces and extracts facial regions using OpenCV.
- Extracts texture features using LBP from YCrCb and HSV color spaces.
- Uses Laplacian variance as an additional image feature.
- Trains an SVM classifier to distinguish real and spoof samples.
- Detects eye blinks using MediaPipe Face Mesh.
- Combines texture classification and blink verification during live detection.
- Evaluates the model using validation accuracy, confusion matrix, FAR, and FRR.

## Dataset Collection

The dataset is collected directly through a webcam when the application is executed. No pre-existing dataset is required.

The application supports four categories:

- **Real:** Capture your face while performing natural movements such as blinking and tilting your head.
- **Photo:** Hold a printed photo or a photo displayed on a phone in front of the camera.
- **Video:** Play a video of yourself on a phone and show it to the camera.
- **Face Mask:** Hold a face mask in front of your face to collect mask-related spoof samples.

During my testing, I used photos and video replays for spoof testing. The application also supports face-mask sample collection, allowing other users to experiment with their own face masks.

The collected images are automatically organised into separate training and validation folders.

## Project Workflow

### 1. Data Collection

The application captures face samples through the webcam for each selected category. Each collection session includes on-screen instructions and a countdown before recording begins.

### 2. Feature Extraction

Detected face images are resized and processed to extract LBP texture features from YCrCb and HSV color spaces. Laplacian variance is also calculated as an additional feature.

### 3. Model Training

An SVM classifier with an RBF kernel is trained using the extracted features. The model classifies samples into two groups: real and spoof.

### 4. Model Evaluation

The trained model is evaluated using the validation dataset. The application calculates validation accuracy, confusion matrix, False Acceptance Rate (FAR), False Rejection Rate (FRR), and per-category accuracy.

### 5. Live Anti-Spoofing Detection

The trained model analyses face texture through the webcam. MediaPipe Face Mesh detects facial landmarks and eye blinks. Both checks are used to display the live verification result.

## Installation

Install the required dependencies:

```bash
pip install opencv-python numpy scikit-image scikit-learn joblib mediapipe
```

**Note:** Python 3.10 or 3.11 is recommended for MediaPipe compatibility.

## How to Run

**Step 1: Collect Dataset**

```bash
python app.py collect
```

Follow the instructions displayed on the webcam window and press `SPACE` to start each collection session.

**Step 2: Train the Model**

```bash
python app.py train
```

The model is trained using the collected dataset and saved as `texture_model.pkl`.

**Step 3: Run Live Detection**

```bash
python app.py live
```

The webcam window displays the anti-spoofing verification result. Press `q` to exit.

## Evaluation Metrics

The training process reports the following metrics:

- **Validation Accuracy:** Percentage of correctly classified validation samples.
- **Confusion Matrix:** Comparison of actual and predicted classifications.
- **False Acceptance Rate (FAR):** Percentage of spoof samples incorrectly classified as real.
- **False Rejection Rate (FRR):** Percentage of real samples incorrectly classified as spoof.
- **Per-Category Accuracy:** Classification accuracy for real, photo, video, and mask samples.

## Limitations

- Detection performance depends on the quality and diversity of the collected dataset.
- Texture-based classification may be affected by lighting and environmental conditions.
- Eye-blink verification provides an additional liveness check but does not guarantee detection of every spoof attempt.
- Face-mask testing depends on the samples collected for the mask category.
