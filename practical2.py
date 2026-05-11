# Practical - 02
# Perform data cleaning, transformation,
# and analysis using Pandas and NumPy

# -----------------------------
# IMPORT LIBRARIES
# -----------------------------
import pandas as pd
import numpy as np

# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_csv("sample_students.csv")

print("Original Data :\n")
print(df)

# -----------------------------
# DATA CLEANING
# -----------------------------

# Handle missing values
print("\nMissing Values :")
print(df.isnull())

print("\nCount of Missing Values :")
print(df.isnull().sum())

# Count values including NaN
print("\nName Column Count :")
print(df["Name"].value_counts(dropna=False))

# Fill missing marks with average
df["Marks"].fillna(df["Marks"].mean(), inplace=True)

# Remove duplicate rows
df.drop_duplicates(inplace=True)

# -----------------------------
# DATA TRANSFORMATION
# -----------------------------

# Add Grade Column
def assign_grade(marks):

    if marks >= 90:
        return "A"

    elif marks >= 80:
        return "B"

    elif marks >= 70:
        return "C"

    else:
        return "D"


df["Grade"] = df["Marks"].apply(assign_grade)

# Normalize Marks (Min-Max Scaling)
df["Normalized_Marks"] = (
    (df["Marks"] - df["Marks"].min()) /
    (df["Marks"].max() - df["Marks"].min())
)

print("\nTransformed Data :\n")
print(df)

# -----------------------------
# DATA ANALYSIS
# -----------------------------

# Statistical Summary
print("\nStatistical Summary :\n")
print(df.describe())

# Group By (Average marks by city)
if "City" in df.columns:
    print("\nAverage Marks by City :\n")
    print(df.groupby("City")["Marks"].mean())

# Highest and Lowest Marks
print("\nHighest Marks :", df["Marks"].max())
print("Lowest Marks :", df["Marks"].min())

# Filter High Scorers
print("\nStudents with marks > 85 :\n")
print(df[df["Marks"] > 85])

# -----------------------------
# SAVE CLEANED DATA
# -----------------------------
df.to_csv("cleaned_students.csv", index=False)

print("\nCleaned data saved as 'cleaned_students.csv'")

# Read saved file
df = pd.read_csv("cleaned_students.csv")

print("\nSaved File Data :\n")
print(df)