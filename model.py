# Decision Tree Model using IBM HR Dataset
# Author: Geofrey Barasa
# Description: Predicts whether a candidate is suitable for employment

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

# =========================
# 1. Load Dataset
# =========================
df = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")

# =========================
# 2. Create Derived (Proxy) Columns
# =========================

# Simulated Technical Test Score
df['technical_test_score'] = (
    df['JobInvolvement'] * 20 +
    df['PerformanceRating'] * 10 +
    (df['TotalWorkingYears'] / df['TotalWorkingYears'].max()) * 30
).round(1)

# Simulated Interview Score
df['interview_score'] = (
    df['JobSatisfaction'] * 2 +
    df['WorkLifeBalance'] * 1.5 +
    (df['YearsAtCompany'] / df['YearsAtCompany'].max()) * 3
).round(1)

# Convert to realistic range
df['technical_test_score'] = df['technical_test_score'].clip(0, 100)
df['interview_score'] = df['interview_score'].clip(0, 10)

# Previous employment (Yes/No)
df['previous_employment'] = np.where(df['NumCompaniesWorked'] > 0, 'Yes', 'No')

# Years of experience
df['years_of_experience'] = df['TotalWorkingYears']

# Education level
df['education_level'] = df['EducationField']

# Target variable — suitable for employment
df['suitable_for_employment'] = np.where(
    (df['technical_test_score'] >= 60) & (df['interview_score'] >= 6),
    'Yes', 'No'
)

# =========================
# 3. Prepare Data
# =========================
features = ['technical_test_score', 'interview_score', 'years_of_experience']
X = df[features]
y = df['suitable_for_employment']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# =========================
# 4. Train Decision Tree
# =========================
model = DecisionTreeClassifier(criterion='entropy', max_depth=4, random_state=42)
model.fit(X_train, y_train)

# =========================
# 5. Evaluate Model
# =========================
y_pred = model.predict(X_test)

print("\n✅ Model Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# =========================
# 6. Visualize Decision Tree
# =========================
plt.figure(figsize=(14, 8))
plot_tree(model, feature_names=features, class_names=['No', 'Yes'], filled=True, rounded=True)
plt.title("Decision Tree: Candidate Selection Model")
plt.show()
