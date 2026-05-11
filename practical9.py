# Experiment - 9
# Aim : Image Classification using CNN

import numpy as np
import tensorflow as tf

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense
)


# =========================================================
# LOAD DATASET
# =========================================================

(X_train, y_train), (X_test, y_test) = \
    tf.keras.datasets.mnist.load_data()


# =========================================================
# NORMALIZATION
# =========================================================

X_train = X_train / 255.0
X_test = X_test / 255.0


# =========================================================
# RESHAPE DATA
# =========================================================

X_train = X_train.reshape(-1, 28, 28, 1)

X_test = X_test.reshape(-1, 28, 28, 1)


# =========================================================
# BUILD CNN MODEL
# =========================================================

model = Sequential()

model.add(
    Conv2D(
        32,
        (3, 3),
        activation='relu',
        input_shape=(28, 28, 1)
    )
)

model.add(
    MaxPooling2D((2, 2))
)

model.add(
    Conv2D(
        64,
        (3, 3),
        activation='relu'
    )
)

model.add(
    MaxPooling2D((2, 2))
)

model.add(Flatten())

model.add(
    Dense(
        128,
        activation='relu'
    )
)

model.add(
    Dense(
        10,
        activation='softmax'
    )
)


# =========================================================
# COMPILE MODEL
# =========================================================

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)


# =========================================================
# TRAIN MODEL
# =========================================================

model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=64
)


# =========================================================
# TEST MODEL
# =========================================================

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test
)

print("Test Accuracy :", test_accuracy)


# =========================================================
# PREDICTION
# =========================================================

prediction = model.predict(X_test[:1])

print(
    "Predicted Digit :",
    np.argmax(prediction)
)