# CNN-Fashion-MNIST
Convolutional Neural Network using the Fashion MNIST dataset in Keras


**Overview**

This project implements a 6-layer Convolutional Neural Network (CNN)
to classify the Fashion MNIST dataset.

The Fashion MNIST dataset contains 70,000 grayscale images (28x28 pixels)
of clothing items across 10 categories.



**Model Architecture (Six Layers)**
1. Conv2D (32 filters)
2. MaxPooling2D
3. Conv2D (64 filters)
4. Flatten
5. Dense (128 neurons)
6. Dense (10 output classes - Softmax)
   


**Requirements**
Python:
- TensorFlow
- NumPy
- Matplotlib

R:
- keras
- tensorflow



**How to Run (Python)**

1. Install dependencies:
   pip install tensorflow matplotlib numpy

2. Run script:
   python cnn_fashion_mnist.py

The script:
- Trains the model
- Predicts two images
- Displays predicted vs actual labels
- Shows confidence scores



**How to Run (R)**

1. Install keras:
   install.packages("keras")
   library(keras)
   install_keras()

2. Run:
   source("cnn_fashion_mnist.R")

Output
The program prints:
- Predicted label
- Actual label
- Confidence score
- Displays image visualization
