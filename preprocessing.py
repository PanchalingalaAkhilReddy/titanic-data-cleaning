"""
Task 1: Data Cleaning & Preprocessing
AI & ML Internship - Elevate Labs

Objective: Learn how to clean and prepare raw data for ML.
Dataset: Titanic Dataset

Steps performed:
1. Import the dataset and explore basic info (nulls, data types).
2. Handle missing values using mean/median/imputation.
3. Convert categorical features into numerical using encoding.
4. Normalize/standardize the numerical features.
5. Visualize outliers using boxplots and remove them.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # no display available, save straight to file
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder

sns.set_style("whitegrid")

# ---------------------------------------------------------------
# STEP 1: Import the dataset and explore basic info
# ---------------------------------------------------------------
print("=" * 60)
print("STEP 1: Load data and explore basic info")
print("=" * 60)

df = pd.read_csv("data/titanic.csv")
print(f"\nShape: {df.shape}")
print("\nData types:\n", df.dtypes)
print("\nMissing values per column:\n", df.isnull().sum())
print("\nFirst 5 rows:\n", df.head())

with open("outputs/step1_info.txt", "w") as f:
    f.write("SHAPE: " + str(df.shape) + "\n\n")
    f.write("DTYPES:\n" + df.dtypes.to_string() + "\n\n")
    f.write("MISSING VALUES:\n" + df.isnull().sum().to_string() + "\n\n")
    f.write("DESCRIBE (numeric):\n" + df.describe().to_string() + "\n")

# ---------------------------------------------------------------
# STEP 2: Handle missing values
# ---------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 2: Handle missing values")
print("=" * 60)

# Age -> has meaningful missing values (~20%): impute with median (skewed distribution)
df["Age"] = df["Age"].fillna(df["Age"].median())

# Embarked -> only 2 missing: impute with mode (most frequent port)
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Cabin -> ~77% missing, too sparse to impute meaningfully.
# Convert into a binary feature "HasCabin" instead of dropping all info.
df["HasCabin"] = df["Cabin"].notnull().astype(int)
df.drop(columns=["Cabin"], inplace=True)

# Drop columns that don't carry predictive signal in raw form
# (Name/Ticket/PassengerId are unique identifiers/free text)
df.drop(columns=["PassengerId", "Name", "Ticket"], inplace=True)

print("\nMissing values after cleaning:\n", df.isnull().sum())

# ---------------------------------------------------------------
# STEP 3: Encode categorical features
# ---------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 3: Encode categorical features")
print("=" * 60)

# Sex -> binary -> Label Encoding is appropriate (male/female, ordinal-like binary)
le = LabelEncoder()
df["Sex"] = le.fit_transform(df["Sex"])  # female=0, male=1

# Embarked -> 3 unrelated categories (no order) -> One-Hot Encoding is appropriate
df = pd.get_dummies(df, columns=["Embarked"], prefix="Embarked", drop_first=True)

print("\nColumns after encoding:\n", df.columns.tolist())
print(df.head())

# ---------------------------------------------------------------
# STEP 4: Visualize & remove outliers (BEFORE scaling, using IQR)
# ---------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 4: Visualize outliers with boxplots and remove them")
print("=" * 60)

numeric_cols = ["Age", "Fare", "SibSp", "Parch"]

fig, axes = plt.subplots(1, len(numeric_cols), figsize=(16, 5))
for ax, col in zip(axes, numeric_cols):
    sns.boxplot(y=df[col], ax=ax, color="#4C72B0")
    ax.set_title(f"{col} (before outlier removal)")
plt.tight_layout()
plt.savefig("images/boxplots_before.png", dpi=150)
plt.close()

def remove_outliers_iqr(data, cols):
    data = data.copy()
    for col in cols:
        Q1 = data[col].quantile(0.25)
        Q3 = data[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        before = len(data)
        data = data[(data[col] >= lower) & (data[col] <= upper)]
        removed = before - len(data)
        print(f"  {col}: removed {removed} rows (bounds [{lower:.2f}, {upper:.2f}])")
    return data

# Note: SibSp and Parch are discrete, zero-inflated COUNT variables (most
# passengers travel alone), not continuous measurements. Applying the IQR
# rule to them would flag almost every nonzero value as an "outlier" and
# wipe out a third of the dataset for no good reason. Outlier removal via
# IQR is only appropriate for the genuinely continuous columns: Age, Fare.
outlier_cols = ["Age", "Fare"]
print("\nRemoving outliers using IQR method (1.5*IQR rule) on continuous columns only:")
df_clean = remove_outliers_iqr(df, outlier_cols)
print(f"\nRows before: {len(df)}  |  Rows after: {len(df_clean)}")

fig, axes = plt.subplots(1, len(numeric_cols), figsize=(16, 5))
for ax, col in zip(axes, numeric_cols):
    sns.boxplot(y=df_clean[col], ax=ax, color="#55A868")
    ax.set_title(f"{col} (after outlier removal)")
plt.tight_layout()
plt.savefig("images/boxplots_after.png", dpi=150)
plt.close()

df = df_clean.reset_index(drop=True)

# ---------------------------------------------------------------
# STEP 5: Normalize / standardize numerical features
# ---------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 5: Standardize numerical features")
print("=" * 60)

scale_cols = ["Age", "Fare", "SibSp", "Parch"]
scaler = StandardScaler()
df[scale_cols] = scaler.fit_transform(df[scale_cols])

print("\nScaled feature stats (mean ~0, std ~1):\n", df[scale_cols].describe().loc[["mean", "std"]])

# Correlation heatmap of the final cleaned dataset
plt.figure(figsize=(9, 7))
sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", square=True)
plt.title("Correlation Heatmap - Cleaned Titanic Data")
plt.tight_layout()
plt.savefig("images/correlation_heatmap.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# Save final cleaned dataset
# ---------------------------------------------------------------
df.to_csv("outputs/titanic_cleaned.csv", index=False)

print("\n" + "=" * 60)
print("DONE. Final cleaned dataset saved to outputs/titanic_cleaned.csv")
print("=" * 60)
print(df.head())
print(f"\nFinal shape: {df.shape}")
