# Practical - 06
# Ensemble Models : Random Forest & Gradient Boosting

# =========================================================
# A) ENSEMBLE LEARNING
# =========================================================

# Ensemble learning combines multiple models
# to improve accuracy and performance.

# 1) Random Forest
# - Uses multiple decision trees
# - Works on bagging
# - Reduces overfitting
# - Each tree is trained on random data samples

# 2) Gradient Boosting
# - Uses sequential learning
# - Each model corrects previous errors
# - Works on boosting technique
# - More accurate but slower than Random Forest


# =========================================================
# IMPORT LIBRARIES
# =========================================================

import pandas as pd
import numpy as np

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from sklearn.metrics import accuracy_score


# =========================================================
# LOAD DATASET
# =========================================================

data = load_iris()

X = data.data
Y = data.target


# =========================================================
# SPLIT DATA
# =========================================================

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y,
    test_size=0.2,
    random_state=42
)


# =========================================================
# A) RANDOM FOREST
# =========================================================

rf_model = RandomForestClassifier(
    n_estimators=100
)

# Train Model
rf_model.fit(X_train, Y_train)

# Prediction
rf_pred = rf_model.predict(X_test)

# Accuracy
rf_accuracy = accuracy_score(Y_test, rf_pred)

print("Random Forest Accuracy :", rf_accuracy)


# =========================================================
# B) GRADIENT BOOSTING
# =========================================================

gb_model = GradientBoostingClassifier(
    n_estimators=100
)

# Train Model
gb_model.fit(X_train, Y_train)

# Prediction
gb_pred = gb_model.predict(X_test)

# Accuracy
gb_accuracy = accuracy_score(Y_test, gb_pred)

print("Gradient Boosting Accuracy :", gb_accuracy)