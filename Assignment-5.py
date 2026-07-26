import os
import shutil
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

print("=" * 60)
print("TASK 1: DATA UNDERSTANDING")
print("=" * 60)

dataset_file = 'WA_Fn-UseC_-HR-Employee-Attrition.csv'
# The dataset is in the parent directory, but let's copy it here if it's there.
parent_dataset_path = os.path.join('..', dataset_file)
if not os.path.exists(dataset_file) and os.path.exists(parent_dataset_path):
    print(f"Copying {dataset_file} from parent directory...")
    shutil.copy(parent_dataset_path, dataset_file)
elif not os.path.exists(dataset_file):
    print(f"Error: Dataset {dataset_file} not found!")
    exit(1)

df = pd.read_csv(dataset_file)

print("\nFirst 5 records:")
print(df.head())

# Identify features
print("\nDataset Shape:", df.shape)

numerical_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_features = df.select_dtypes(include=['object']).columns.tolist()

if 'Attrition' in categorical_features:
    categorical_features.remove('Attrition')

target = 'Attrition'

print(f"\nNumerical Features ({len(numerical_features)}): {numerical_features[:5]}... (total {len(numerical_features)})")
print(f"Categorical Features ({len(categorical_features)}): {categorical_features[:5]}... (total {len(categorical_features)})")
print(f"Target Variable: {target}")

print("\nDataset Information:")
print(df.info())

print("\nSummary Statistics:")
print(df.describe())

print("\n" + "=" * 60)
print("TASK 2: DATA PREPROCESSING")
print("=" * 60)

print("\nMissing Values:")
missing = df.isnull().sum()
print(missing[missing > 0] if missing.any() else "No missing values found")

# Remove unnecessary columns
cols_to_drop = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
df = df.drop(columns=[col for col in cols_to_drop if col in df.columns])
print(f"\nRemoved unnecessary columns: {cols_to_drop}")
print(f"New Dataset Shape: {df.shape}")

# Encode target variable
df['Attrition'] = df['Attrition'].map({'Yes': 1, 'No': 0})
print("\nTarget 'Attrition' encoded: Yes=1, No=0")

# Encode other categorical variables
le_dict = {}
cat_cols = df.select_dtypes(include=['object']).columns
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le

print("Categorical variables encoded.")

# Split features and target
X = df.drop('Attrition', axis=1)
y = df['Attrition']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

print("\n" + "=" * 60)
print("TASK 3: MODEL DEVELOPMENT")
print("=" * 60)

# Model 1: Decision Tree Classifier
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)
dt_pred = dt_model.predict(X_test)
print("\nDecision Tree Classifier trained.")

# Model 2: Random Forest Classifier
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
print("Random Forest Classifier trained (100 estimators).")

print("\n" + "=" * 60)
print("TASK 4: MODEL EVALUATION AND COMPARISON")
print("=" * 60)

def evaluate_model(name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    print(f"\n--- {name} Metrics ---")
    print(f"Accuracy:  {acc:.4f} ({acc*100:.2f}%)")
    print(f"Precision: {prec:.4f} ({prec*100:.2f}%)")
    print(f"Recall:    {rec:.4f} ({rec*100:.2f}%)")
    print(f"F1-Score:  {f1:.4f} ({f1*100:.2f}%)")
    return acc, prec, rec, f1

dt_metrics = evaluate_model("Decision Tree", y_test, dt_pred)
rf_metrics = evaluate_model("Random Forest", y_test, rf_pred)

# Confusion Matrices
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

cm_dt = confusion_matrix(y_test, dt_pred)
sns.heatmap(cm_dt, annot=True, fmt='d', cmap='Blues', ax=axes[0], 
            xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'])
axes[0].set_title('Confusion Matrix - Decision Tree')
axes[0].set_xlabel('Predicted Label')
axes[0].set_ylabel('True Label')

cm_rf = confusion_matrix(y_test, rf_pred)
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens', ax=axes[1], 
            xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'])
axes[1].set_title('Confusion Matrix - Random Forest')
axes[1].set_xlabel('Predicted Label')
axes[1].set_ylabel('True Label')

plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
plt.close()
print("\nConfusion matrices saved as 'confusion_matrices.png'")

# Feature Importance Plot (Random Forest)
feature_importances = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

plt.figure(figsize=(10, 8))
sns.barplot(x='Importance', y='Feature', data=feature_importances.head(15), hue='Feature', palette='viridis', legend=False)
plt.title('Top 15 Feature Importances (Random Forest)')
plt.xlabel('Relative Importance')
plt.ylabel('Feature')
plt.tight_layout()
plt.savefig('feature_importance_rf.png', dpi=300, bbox_inches='tight')
plt.close()
print("Feature importance plot saved as 'feature_importance_rf.png'")

print("\n" + "=" * 60)
print("OBSERVATIONS")
print("=" * 60)
obs = f"""
1. The Random Forest model achieved a higher overall accuracy ({rf_metrics[0]*100:.1f}%) compared to the Decision Tree ({dt_metrics[0]*100:.1f}%), demonstrating the benefit of ensemble learning.
2. Precision is notably higher in the Random Forest model ({rf_metrics[1]*100:.1f}%) versus the Decision Tree ({dt_metrics[1]*100:.1f}%), meaning it has fewer false positives when predicting attrition.
3. The Decision Tree actually has slightly better recall ({dt_metrics[2]*100:.1f}% vs {rf_metrics[2]*100:.1f}%), finding more of the actual attriters, but at the cost of many more false positives.
4. Overall, Random Forest's F1-Score ({rf_metrics[3]:.4f}) is much more balanced than the Decision Tree ({dt_metrics[3]:.4f}), making it a more reliable model for this dataset.
"""
print(obs)

print("=" * 60)
print("BONUS: HYPERPARAMETER TUNING")
print("=" * 60)

# Tuning Random Forest n_estimators
print("Tuning Random Forest n_estimators...")
estimators = [10, 50, 100, 200, 500]
best_acc = 0
best_n = 0
for n in estimators:
    rf_tune = RandomForestClassifier(n_estimators=n, random_state=42)
    rf_tune.fit(X_train, y_train)
    acc = accuracy_score(y_test, rf_tune.predict(X_test))
    if acc > best_acc:
        best_acc = acc
        best_n = n

print(f"Optimal n_estimators from {estimators} is {best_n} with an accuracy of {best_acc:.4f}.")
print("Effect of n_estimators: Increasing the number of trees generally improves the model's robustness and accuracy up to a point, after which performance plateaus while computational cost increases.")

print("\n" + "=" * 60)
print("TASK 5: CONCLUSION")
print("=" * 60)

conclusion = """
Conclusion:
The Random Forest classifier performed better overall compared to the single Decision Tree, achieving higher accuracy and precision, leading to a superior F1-Score. While the Decision Tree found slightly more attrited employees (higher recall), it produced too many false positives. Random Forest often outperforms single Decision Trees because it is an ensemble method; it builds multiple uncorrelated trees and averages their predictions, significantly reducing the variance and overfitting that single trees suffer from. 

One major limitation of a single Decision Tree is its tendency to overfit the training data, capturing noise and leading to poor generalization on unseen data. Conversely, one limitation of a Random Forest is its lack of interpretability; unlike a single decision tree that can be easily visualized and understood as a set of rules, a Random Forest acts as a "black box" due to the aggregation of hundreds of separate trees.
"""
print(conclusion.strip())

with open('conclusion.txt', 'w') as f:
    f.write(conclusion.strip())

print("\nConclusion saved to 'conclusion.txt'")
print("\nASSIGNMENT 5 COMPLETE")
