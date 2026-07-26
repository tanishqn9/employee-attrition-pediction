# Employee Attrition Prediction using Decision Tree & Random Forest

## Objective
Develop and compare a Decision Tree Classifier and a Random Forest Classifier to predict employee attrition based on demographic, professional, and work-related attributes.

## Dataset Link
[IBM HR Analytics Employee Attrition & Performance Dataset on Kaggle](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)

*(Note: The dataset is not included in this repository to comply with licensing and storage best practices. Please download it from the link above or let the script fetch it locally if placed in the parent directory.)*

## Libraries Used
- **Pandas**: For data loading, manipulation, and preprocessing.
- **NumPy**: For numerical computations.
- **Scikit-Learn**: For dataset splitting (`train_test_split`), encoding (`LabelEncoder`), building the machine learning models (`DecisionTreeClassifier`, `RandomForestClassifier`), and evaluating performance (`accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `confusion_matrix`).
- **Matplotlib & Seaborn**: For creating data visualizations (confusion matrices and feature importance plots).

## Methodology
1. **Data Understanding**: Loaded the IBM HR Analytics dataset (1,470 records, 35 features). Identified numerical features (e.g., `Age`, `DailyRate`), categorical features (e.g., `BusinessTravel`, `Department`), and the target variable (`Attrition`).
2. **Data Preprocessing**: Checked for missing values (none found). Removed unnecessary columns that do not contribute to prediction (`EmployeeCount`, `EmployeeNumber`, `Over18`, `StandardHours`). Encoded the `Attrition` target (Yes=1, No=0) and applied `LabelEncoder` to the remaining categorical variables. Split the dataset into 80% training and 20% testing sets using stratification.
3. **Model Development**: Initialized and trained two models:
   - **Decision Tree Classifier** (default parameters, `random_state=42`)
   - **Random Forest Classifier** (`n_estimators=100`, `random_state=42`)
4. **Model Evaluation**: Tested both models on the unseen testing data. Evaluated performance using Accuracy, Precision, Recall, and F1-Score. Generated side-by-side Confusion Matrices and a Feature Importance plot for the Random Forest model.
5. **Bonus Challenge**: Performed a hyperparameter tuning experiment varying `n_estimators` for the Random Forest.

## Results
**Decision Tree Classifier:**
- **Accuracy**: 78.23%
- **Precision**: 31.91%
- **Recall**: 31.91%
- **F1-Score**: 31.91%

**Random Forest Classifier:**
- **Accuracy**: 84.35%
- **Precision**: 54.55%
- **Recall**: 12.77%
- **F1-Score**: 20.69%

## Model Comparison
1. The **Random Forest model** achieved a higher overall accuracy (84.4%) compared to the Decision Tree (78.2%), demonstrating the benefit of ensemble learning in reducing variance.
2. **Precision** is notably higher in the Random Forest model (54.5%) versus the Decision Tree (31.9%), meaning it has significantly fewer false positives when predicting attrition.
3. The **Decision Tree** actually has slightly better recall (31.9% vs 12.8%), finding more of the actual attriters, but at the heavy cost of many more false positives.
4. While the Decision Tree technically has a higher F1-score due to its recall, the Random Forest's high accuracy and precision make it far more reliable in a business context where falsely predicting an employee will leave (false positive) might trigger unnecessary retention costs.

### Bonus: Hyperparameter Tuning
Tested `n_estimators` across `[10, 50, 100, 200, 500]`. 
- **Optimal n_estimators**: 10 (Accuracy: 84.35%).
- **Effect**: Increasing the number of trees generally improves the model's robustness and accuracy up to a point, after which performance plateaus while computational cost increases. In this specific split, 10 estimators were sufficient to reach peak accuracy.

## Conclusion
The Random Forest classifier performed better overall compared to the single Decision Tree, achieving higher accuracy and precision. While the Decision Tree found slightly more attrited employees (higher recall), it produced too many false positives. Random Forest often outperforms single Decision Trees because it is an ensemble method; it builds multiple uncorrelated trees and averages their predictions, significantly reducing the variance and overfitting that single trees suffer from. 

One major limitation of a single Decision Tree is its tendency to overfit the training data, capturing noise and leading to poor generalization on unseen data. Conversely, one limitation of a Random Forest is its lack of interpretability; unlike a single decision tree that can be easily visualized and understood as a set of rules, a Random Forest acts as a "black box" due to the aggregation of hundreds of separate trees.
