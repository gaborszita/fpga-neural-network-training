import tensorflow as tf
from tensorflow.keras.datasets import mnist
import numpy as np

# Load MNIST
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# Add channel dimension (needed for tf.image.resize)
X_train = X_train[..., tf.newaxis]   # shape: (60000, 28, 28, 1)
X_test  = X_test[..., tf.newaxis]    # shape: (10000, 28, 28, 1)

# Resize to 12x12
X_train_resized = tf.image.resize(X_train, [12, 12]).numpy()
X_test_resized  = tf.image.resize(X_test, [12, 12]).numpy()

# Flatten: (12x12 = 144 features)
X_train_flat = X_train_resized.reshape(-1, 144) / 255.0
X_test_flat  = X_test_resized.reshape(-1, 144) / 255.0

# One-hot encode labels
num_classes = 10
Y_train = np.eye(num_classes)[y_train]
Y_test  = np.eye(num_classes)[y_test]

print("X_train_flat:", X_train_flat.shape)  # (60000, 144)
print("Y_train:", Y_train.shape)            # (60000, 10)

def get_train():
  return X_train_flat, Y_train

def get_test():
  return X_test_flat, Y_test