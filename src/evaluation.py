import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score


def evaluate_model(model: Pipeline, X_val:pd.DataFrame , y_val: pd.Series):
    """
    Evaluates the performance of a trained model on the validation set."""

   
    # Predict the labels for the validation set
    y_pred = model.predict(X_val)
    y_proba = model.predict_proba(X_val)[:, 1]  # Get probabilities for the positive class
    accuracy = accuracy_score(y_val, y_pred)
    roc_auc = roc_auc_score(y_val, y_proba)
    report = classification_report(y_val, y_pred)

    print(f"Validation Accuracy: {accuracy:.4f}")
    print(f"ROC AUC Score: {roc_auc:.4f}")
    print("Classification Report:") 
    print(report)

    
    return accuracy,roc_auc ,report
