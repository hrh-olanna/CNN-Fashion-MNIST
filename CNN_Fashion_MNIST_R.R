
# CNN for Fashion MNIST Classification


# Required Libraries

library(keras)
library(tensorflow)
library(magrittr)     # for %>%
library(ggplot2)
library(dplyr)

# Install keras backend if not already installed
# install_keras()  # Run once if needed


# Load Dataset

fashion <- dataset_fashion_mnist()

trainX <- fashion$train$x
trainY <- fashion$train$y
testX  <- fashion$test$x
testY  <- fashion$test$y

# Data Preprocessing

# Normalize
trainX <- trainX / 255
testX  <- testX / 255

# Reshape for CNN (add channel dimension)
trainX <- array_reshape(trainX, c(nrow(trainX), 28, 28, 1))
testX  <- array_reshape(testX, c(nrow(testX), 28, 28, 1))

# Define Six-Layer CNN


model <- keras_model_sequential() %>%
  
  # Layer 1
  layer_conv_2d(filters = 32,
                kernel_size = c(3,3),
                activation = "relu",
                input_shape = c(28,28,1)) %>%
  
  # Layer 2
  layer_max_pooling_2d(pool_size = c(2,2)) %>%
  
  # Layer 3
  layer_conv_2d(filters = 64,
                kernel_size = c(3,3),
                activation = "relu") %>%
  
  # Layer 4
  layer_flatten() %>%
  
  # Layer 5
  layer_dense(units = 128,
              activation = "relu") %>%
  
  # Layer 6 (Output)
  layer_dense(units = 10,
              activation = "softmax")

# Compile Model

model %>% compile(
  optimizer = "adam",
  loss = "sparse_categorical_crossentropy",
  metrics = c("accuracy")
)

# Train Model

history <- model %>% fit(
  trainX, trainY,
  epochs = 5,
  batch_size = 64,
  validation_data = list(testX, testY)
)

# Make Predictions (2 Images)

preds <- model %>% predict(testX[1:2,,,])

class_idx <- apply(preds, 1, which.max) - 1

class_names <- c(
  "T-shirt/top", "Trouser", "Pullover", "Dress",
  "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
)

for (i in 1:2) {
  cat("\nImage", i, "\n")
  cat("Predicted:", class_names[class_idx[i] + 1], "\n")
  cat("Actual:", class_names[testY[i] + 1], "\n")
  cat("Confidence:", round(max(preds[i,]), 4), "\n")
}

