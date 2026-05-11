# Practical - 7
# Aim : Feature Scaling, Encoding & Selection

# =========================================================
# (i) FEATURE SCALING
# =========================================================
# Feature Scaling standardizes data so all features
# contribute equally.

# =========================================================
# (ii) FEATURE ENCODING
# =========================================================
# Converts categorical data into numerical form.

# =========================================================
# (iii) FEATURE SELECTION
# =========================================================
# Selecting important features to improve model
# performance and reduce overfitting.


# =========================================================
# CODE IMPLEMENTATION
# =========================================================

import pandas as pd
import numpy as np

from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    LabelEncoder
)

from sklearn.model_selection import train_test_split

from sklearn.feature_selection import (
    SelectKBest,
    f_classif
)


# =========================================================
# CREATE DATASET
# =========================================================

data = pd.DataFrame({
    'Age': [22, 25, 47, 52, 46],
    'Salary': [25000, 30000, 50000, 60000, 52000],
    'Gender': ['Male', 'Female', 'Female', 'Male', 'Female'],
    'Purchased': [0, 1, 1, 0, 1]
})

print(data)


# =========================================================
# LABEL ENCODING
# =========================================================

le = LabelEncoder()

data['Gender'] = le.fit_transform(data['Gender'])

print("\nAfter Encoding : \n")
print(data)


# =========================================================
# FEATURE SCALING
# =========================================================

scaler = StandardScaler()

data[['Age', 'Salary']] = scaler.fit_transform(
    data[['Age', 'Salary']]
)

X = data[['Age', 'Salary', 'Gender']]
Y = data['Purchased']

print("\nAfter Scaling : \n")
print(data)


# =========================================================
# FEATURE SELECTION
# =========================================================

selector = SelectKBest(
    score_func=f_classif,
    k=2
)

X_new = selector.fit_transform(X, Y)

print("\nSelected Features : \n")
print(X_new)