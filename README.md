# 🦀 Crab Species Classification Using CNN and SVM

## Project Overview

This project classifies crab species using Deep Learning (CNN) and Machine Learning (SVM) models.

The objective was to compare the performance of Convolutional Neural Networks (CNN) and Support Vector Machines (SVM) for image classification and determine which model provides better accuracy.

The application also allows users to upload a crab image and automatically predicts the crab species with a confidence score.

---

## Dataset

The dataset contains images of three crab species:

1. Callinectes sapidus
2. King Crab
3. Sally Lightfoot Crab

Dataset Structure:

Crab_Data/

├── Callinectes sapidus/

├── king crab/

└── sally lightfoot crab/

---

## Technologies Used

* Python
* TensorFlow
* Keras
* Scikit-Learn
* VGG16
* NumPy
* Matplotlib
* Pillow
* Tkinter
* VS Code

---

## Project Workflow

### Step 1: Data Preparation

* Organized images into class-specific folders.
* Used ImageDataGenerator for image preprocessing.
* Applied image normalization using rescale = 1/255.

---

### Step 2: CNN Model Development

Built a CNN model using:

* Conv2D Layer
* MaxPooling2D Layer
* Flatten Layer
* Dense Layer
* Softmax Output Layer

Model Configuration:

* Optimizer: Adam
* Loss Function: Categorical Crossentropy
* Epochs: 12

---

### Step 3: Feature Extraction Using VGG16

Used pretrained VGG16 model:

* include_top=False
* ImageNet Weights

Extracted deep image features from crab images.

---

### Step 4: SVM Classification

Used extracted VGG16 features as input to SVM.

Configuration:

* Kernel: Linear
* C = 1.0

---

### Step 5: Performance Comparison

Model Results:

| Model | Accuracy |
| ----- | -------- |
| SVM   | 83.33%   |
| CNN   | 91.30%   |

CNN outperformed SVM for crab species classification.

---

### Step 6: Image Upload and Prediction

Implemented a file upload feature using Tkinter.

User can:

* Upload a crab image
* View image preview
* Receive species prediction
* View confidence score

---

## Features

✅ CNN Training

✅ SVM Training

✅ Accuracy Comparison

✅ Model Saving

✅ Image Upload

✅ Species Prediction

✅ Confidence Score Display

---

## Installation

Clone the repository:

git clone <repository-url>

Move into project directory:

cd 09_Crab_Species_Classification_CNN_SVM

Install dependencies:

pip install -r requirements.txt

Run the project:

python main.py

---

## Sample Output

Species: King Crab

Confidence: 96.45%

---

## Future Improvements

* Streamlit Web Application
* FastAPI Deployment
* Docker Containerization
* Cloud Deployment
* Mobile-Friendly Interface

---

## Author

Bipin Yadav

Python Developer | AI Engineer | FastAPI | SQL
