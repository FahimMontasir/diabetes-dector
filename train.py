import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix, 
                            accuracy_score, precision_score, recall_score, 
                            f1_score, roc_auc_score)



df = pd.read_csv('data/diabetes.csv')
print(f"Dataset shape: {df.shape}")
print(df.head())

# data preprocessing
df_processed = df.copy()

zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in zero_cols:
    df_processed[col] = df_processed[col].replace(0, np.nan)
    df_processed[col] = df_processed[col].fillna(df_processed[col].median())

numerical_cols = df_processed.select_dtypes(include=[np.number]).columns.drop('Outcome')
for col in numerical_cols:
    Q1 = df_processed[col].quantile(0.25)
    Q3 = df_processed[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df_processed[col] = df_processed[col].clip(lower=lower_bound, upper=upper_bound)

df_processed['BMI_Age_Interaction'] = df_processed['BMI'] * df_processed['Age']
df_processed['Glucose_Insulin_Ratio'] = df_processed['Glucose'] / (df_processed['Insulin'] + 1)
df_processed['Age_Group'] = pd.cut(df_processed['Age'], bins=[0, 30, 50, 100], labels=[0, 1, 2])
df_processed['Age_Group'] = df_processed['Age_Group'].astype(int)

print(f"Preprocessed shape: {df_processed.shape}")

X = df_processed.drop('Outcome', axis=1)
y = df_processed['Outcome']
feature_names = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")


# Pipeline 
pipeline = Pipeline([
    ('scaler', RobustScaler()),
    ('classifier', RandomForestClassifier(random_state=42))
])



# model training
pipeline.fit(X_train, y_train)
train_accuracy = accuracy_score(y_train, pipeline.predict(X_train))
print(f"Training accuracy: {train_accuracy:.4f}")



# Cross validation
cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring='accuracy')
print(f"CV scores: {cv_scores}")
print(f"Mean: {cv_scores.mean():.4f} | Std: {cv_scores.std():.4f}")

# Hyperparameter tuning
param_grid = {
    'classifier__n_estimators': [50, 100, 200],
    'classifier__max_depth': [10, 20, 30, None],
    'classifier__min_samples_split': [2, 5, 10],
    'classifier__min_samples_leaf': [1, 2, 4],
    'classifier__max_features': ['sqrt', 'log2']
}

grid_search = GridSearchCV(
    pipeline, 
    param_grid, 
    cv=3, 
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)
print(f"\nBest score: {grid_search.best_score_:.4f}")
print(f"Best parameters: {grid_search.best_params_}")

# Best model selection
best_model = grid_search.best_estimator_
classifier = best_model.named_steps['classifier']
print(f"Trees: {classifier.n_estimators} | Max depth: {classifier.max_depth}")



# model evaluation
y_pred = best_model.predict(X_test)
y_pred_proba = best_model.predict_proba(X_test)[:, 1]

print(f"\nAccuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
print(f"F1-Score:  {f1_score(y_test, y_pred):.4f}")
print(f"ROC-AUC:   {roc_auc_score(y_test, y_pred_proba):.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['No Diabetes', 'Diabetes']))

print("\nFeature Importance:")
importances = classifier.feature_importances_
feature_importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
}).sort_values('Importance', ascending=False)
print(feature_importance_df.to_string(index=False))




print("\nSaving model...")

with open("diabetes_model.pkl", "wb") as f:
    pickle.dump(best_model, f)

print("✓ Model saved as 'diabetes_model.pkl'")


