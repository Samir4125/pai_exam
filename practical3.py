# Practical - 03
# Evaluate Classification and Regression Models
# using Scikit-Learn

# =========================================================
# CLASSIFICATION USING LOGISTIC REGRESSION
# =========================================================

# Import Libraries
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load Dataset
iris = load_iris()

X = iris.data
Y = iris.target

df = pd.DataFrame(X, columns=iris.feature_names)
df["Species"] = iris.target

print(df.head())

print("Feature Names :", iris.feature_names)
print("Target Names :", iris.target_names)

# Split Data
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y,
    test_size=0.3,
    random_state=42
)

# Create Model
model = LogisticRegression(max_iter=200)

# Train Model
model.fit(X_train, Y_train)

# Prediction
Y_pred = model.predict(X_test)

# Confusion Matrix
cm = confusion_matrix(Y_test, Y_pred)

# Evaluation
print("\nAccuracy :", accuracy_score(Y_test, Y_pred))

print("\nConfusion Matrix :\n")
print(confusion_matrix(Y_test, Y_pred))

print("\nClassification Report :\n")
print(classification_report(Y_test, Y_pred))

print("\nTrain Score :", model.score(X_train, Y_train))
print("Test Score :", model.score(X_test, Y_test))


# =========================================================
# REGRESSION USING LINEAR REGRESSION
# =========================================================

from sklearn.linear_model import LinearRegression
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score

# Load Dataset
diabetes = load_diabetes()

X = diabetes.data
Y = diabetes.target

df = pd.DataFrame(X, columns=diabetes.feature_names)

print("\nDiabetes Dataset :\n")
print(df.head())

# Split Data
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y,
    test_size=0.3,
    random_state=42
)

# Create Model
model = LinearRegression()

# Train Model
model.fit(X_train, Y_train)

# Prediction
Y_pred = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(Y_test, Y_pred)

mse = mean_squared_error(Y_test, Y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(Y_test, Y_pred)

print("\nMAE :", mae)

print("MSE :", mse)

print("RMSE :", rmse)

print("R2 Score :", r2)

# Cross Validation
scores = cross_val_score(model, X_train, Y_train, cv=5)

print("\nMean Cross Validation Score :", scores.mean())