# Experiment - 10
# Aim : Build and Train a Simple Deep Learning Model

import numpy as np

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import Dense

from tensorflow.keras.utils import to_categorical

from sklearn.model_selection import train_test_split

from sklearn.datasets import load_iris


# =========================================================
# LOAD DATASET
# =========================================================

data = load_iris()

X = data.data

y = data.target


# =========================================================
# CONVERT OUTPUT TO CATEGORICAL
# =========================================================

y = to_categorical(y, num_classes=3)


# =========================================================
# TRAIN TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)


# =========================================================
# BUILD MODEL
# =========================================================

model = Sequential()

model.add(
    Dense(
        16,
        input_dim=4,
        activation='relu'
    )
)

model.add(
    Dense(
        12,
        activation='relu'
    )
)

model.add(
    Dense(
        3,
        activation='softmax'
    )
)


# =========================================================
# COMPILE MODEL
# =========================================================

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)


# =========================================================
# TRAIN MODEL
# =========================================================

history = model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=5,
    validation_split=0.2
)


# =========================================================
# EVALUATE MODEL
# =========================================================

loss, accuracy = model.evaluate(
    X_test,
    y_test
)

print("Test Accuracy :", accuracy)


# =========================================================
# PREDICTION
# =========================================================

prediction = model.predict(X_test[:1])

print(
    "Predicted Class :",
    np.argmax(prediction)
)