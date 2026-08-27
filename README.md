# Task 1: Data Cleaning & Preprocessing
**AI & ML Internship – Elevate Labs**

## Objective
Learn how to clean and prepare raw data for machine learning, using the Titanic dataset.

## Tools
Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn

## Dataset
Titanic dataset (891 passengers, 12 original columns), sourced from the commonly used
`datasciencedojo/datasets` GitHub repo. Included at `data/titanic.csv`.

## What I did (step by step)

### 1. Imported the dataset and explored basic info
- Loaded with `pandas.read_csv`, checked `.shape`, `.dtypes`, and `.isnull().sum()`.
- Found missing values in `Age` (177), `Cabin` (687), and `Embarked` (2).
- Full output saved to `outputs/step1_info.txt`.

### 2. Handled missing values
- **Age** (177 missing, numeric, moderately skewed) → filled with the **median** rather
  than the mean, since median is more robust to the outliers/skew visible in the Age
  distribution.
- **Embarked** (only 2 missing, categorical) → filled with the **mode** (most frequent
  boarding port), since it's such a small number of missing values that mode imputation
  won't distort the distribution.
- **Cabin** (687 missing, ~77% of the column) → too sparse to impute meaningfully.
  Instead of dropping the information entirely, converted it into a binary feature
  `HasCabin` (1 if a cabin was recorded, 0 otherwise) — having a recorded cabin
  correlates with passenger class/fare and is itself informative.
- Dropped `PassengerId`, `Name`, and `Ticket` — these are unique identifiers / free text
  that don't carry direct predictive signal in raw form.

### 3. Encoded categorical features
- **Sex** → Label Encoding (binary: female=0, male=1). Fine for a two-category feature,
  no false ordinal relationship is implied.
- **Embarked** → One-Hot Encoding (`Embarked_Q`, `Embarked_S`, with `Embarked_C` as the
  dropped baseline). Used one-hot rather than label encoding because the three ports
  have no natural order — label encoding would incorrectly imply e.g. S > Q > C.

### 4. Visualized and removed outliers
- Plotted boxplots for `Age`, `Fare`, `SibSp`, `Parch` (`images/boxplots_before.png`).
- **Important judgment call:** `SibSp` and `Parch` are discrete, zero-inflated *count*
  variables (most passengers traveled alone), not continuous measurements. Applying the
  standard IQR rule to them flags almost every nonzero value as an "outlier" and would
  wipe out ~35% of the dataset for no real reason. Outlier removal via the IQR method
  (1.5×IQR rule) was therefore applied **only to the genuinely continuous columns,
  `Age` and `Fare`**.
- Result: 891 → 718 rows (removed 66 Age outliers, 107 Fare outliers).
- After/before comparison saved to `images/boxplots_before.png` and
  `images/boxplots_after.png`.

### 5. Normalized / standardized numerical features
- Applied `StandardScaler` (z-score standardization: mean 0, std 1) to `Age`, `Fare`,
  `SibSp`, `Parch`.
- Chose standardization over min-max normalization because several downstream ML
  algorithms (logistic regression, SVM, KNN, PCA) assume/benefit from zero-centered,
  unit-variance features, and the data still contains some spread/skew even after
  outlier removal.

## Files in this repo
```
├── preprocessing.py           # Full pipeline, step-by-step, runnable end to end
├── data/
│   └── titanic.csv            # Raw input dataset
├── outputs/
│   ├── step1_info.txt         # Shape, dtypes, missing-value report from Step 1
│   └── titanic_cleaned.csv    # Final cleaned & encoded & scaled dataset
├── images/
│   ├── boxplots_before.png    # Outlier check before removal
│   ├── boxplots_after.png     # Outlier check after removal
│   └── correlation_heatmap.png# Correlation of final cleaned features
└── README.md
```

## How to run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python preprocessing.py
```

## What I learned
Data cleaning, handling missing values (mean/median/mode/flagging), categorical
encoding (label vs. one-hot), feature scaling, and outlier detection/removal.

---

## Interview Questions & Answers

**1. What are the different types of missing data?**
- **MCAR (Missing Completely At Random):** missingness has no relationship to any
  variable, observed or not.
- **MAR (Missing At Random):** missingness relates to other *observed* variables, not
  the missing value itself (e.g., older survey respondents skip a question more often).
- **MNAR (Missing Not At Random):** missingness depends on the *unobserved* value itself
  (e.g., high earners refusing to report income).

**2. How do you handle categorical variables?**
Common approaches: label/ordinal encoding for ordered categories, one-hot encoding for
unordered categories with few levels, target/frequency encoding for high-cardinality
categories, or embeddings for very high-cardinality data in deep learning contexts.

**3. What is the difference between normalization and standardization?**
- **Normalization (min-max scaling):** rescales values into a fixed range, typically
  [0, 1]. Sensitive to outliers.
- **Standardization (z-score scaling):** rescales values to have mean 0 and standard
  deviation 1. Less sensitive to outliers, preferred when data roughly follows a
  Gaussian-like distribution or algorithms assume centered data.

**4. How do you detect outliers?**
Visual methods (boxplots, scatter plots, histograms) and statistical methods (IQR rule
— points beyond Q1 − 1.5×IQR or Q3 + 1.5×IQR; z-score — points beyond ~3 standard
deviations from the mean).

**5. Why is preprocessing important in ML?**
Raw data is messy — missing values, inconsistent scales, and non-numeric categories can
break algorithms or bias them toward high-magnitude features. Clean, well-scaled,
properly encoded data leads to faster convergence, fairer feature weighting, and more
accurate, generalizable models ("garbage in, garbage out").

**6. What is one-hot encoding vs label encoding?**
- **Label encoding** assigns each category an integer (0, 1, 2, ...). Implies an
  order/magnitude relationship, so it's appropriate for ordinal data or binary
  categories.
- **One-hot encoding** creates a separate binary (0/1) column per category. No implied
  order, appropriate for nominal (unordered) categorical data, at the cost of extra
  dimensionality.

**7. How do you handle data imbalance?**
Resampling (oversampling the minority class, e.g. SMOTE; undersampling the majority
class), class-weighted loss functions, choosing evaluation metrics that aren't
accuracy-blind to imbalance (precision/recall, F1, ROC-AUC), or ensemble methods
designed for imbalance (e.g. balanced random forests).

**8. Can preprocessing affect model accuracy?**
Yes, significantly. Poor handling of missing values, unscaled features, or incorrect
encoding can bias models, slow or prevent convergence (e.g. gradient descent-based
models), and lead to misleading feature importances — all of which directly reduce
accuracy and generalization.
