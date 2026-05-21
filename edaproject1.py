# ============================================
# Exploratory Data Analysis (EDA) Project
# ============================================

# Step 1: Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------
# Step 2: Load Dataset
# Replace 'your_dataset.csv' with your dataset file
# Example: df = pd.read_csv('data.csv')
# --------------------------------------------

df = pd.read_csv('dataset.csv')

# --------------------------------------------
# Step 3: Display First 5 Rows
# --------------------------------------------

print("\n===== FIRST 5 ROWS =====")
print(df.head())

# --------------------------------------------
# Step 4: Dataset Shape
# --------------------------------------------

print("\n===== DATASET SHAPE =====")
print(df.shape)

# --------------------------------------------
# Step 5: Dataset Information
# --------------------------------------------

print("\n===== DATASET INFORMATION =====")
print(df.info())

# --------------------------------------------
# Step 6: Check Missing Values
# --------------------------------------------

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# --------------------------------------------
# Step 7: Remove Duplicate Rows
# --------------------------------------------

df = df.drop_duplicates()

print("\n===== AFTER REMOVING DUPLICATES =====")
print(df.shape)

# --------------------------------------------
# Step 8: Statistical Summary
# --------------------------------------------

print("\n===== STATISTICAL SUMMARY =====")
print(df.describe())

# --------------------------------------------
# Step 9: Correlation Matrix
# --------------------------------------------

plt.figure(figsize=(12, 8))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap='coolwarm',
    linewidths=0.5
)

plt.title("Correlation Matrix")
plt.show()

# --------------------------------------------
# Step 10: Histograms
# --------------------------------------------

df.hist(figsize=(12, 10))

plt.suptitle("Histograms of Numerical Features")
plt.show()

# --------------------------------------------
# Step 11: Boxplots for Outlier Detection
# --------------------------------------------

numeric_columns = df.select_dtypes(include=np.number)

plt.figure(figsize=(15, 8))

sns.boxplot(data=numeric_columns)

plt.title("Boxplot for Outlier Detection")
plt.xticks(rotation=45)

plt.show()

# --------------------------------------------
# Step 12: Pairplot
# --------------------------------------------

sns.pairplot(df)

plt.show()

# --------------------------------------------
# Step 13: Countplot for Categorical Column
# Replace 'column_name' with your column name
# --------------------------------------------

# Example:
sns.countplot(x='Gender', data=df)
plt.show()

# --------------------------------------------
# Step 14: Insights
# --------------------------------------------

print("\n===== INSIGHTS =====")
print("1. Dataset analyzed successfully.")
print("2. Missing values identified.")
print("3. Correlations between features visualized.")
print("4. Outliers detected using boxplots.")
print("5. Patterns and trends identified using graphs.")

df.to_csv('cleaned_dataset.csv', index=False)

print("\nCleaned dataset saved successfully!")
