import os
import pandas as pd
from sklearn.pipeline import Pipeline
from .data_loader import load_test_data
from .config import PREDICTIONS_PATH

def generate_predictions(model: Pipeline, X_test: pd.DataFrame, predictions_column:str = 'predicted_risk_flag') -> str:
    preds = model.predict(X_test)
    output_df = X_test.copy()
    output_df[predictions_column] = preds

    #ensure the directory exists
    os.makedirs(os.path.dirname(PREDICTIONS_PATH), exist_ok=True)
    output_df.to_csv(PREDICTIONS_PATH, index=False) 
    return PREDICTIONS_PATH
