from sklearn.linear_model import LogisticRegression 
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from .preprocessing import build_preprocessor
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import RandomizedSearchCV  , GridSearchCV

def build_model(preprocessor):
    """Build a machine learning model pipeline with preprocessing and logistic regression."""
    classifier = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('smote', SMOTE(random_state=42)),
        ('classifier', classifier)
    ])
    return model

def build_random_forest_model(preprocessor):
    """Build a machine learning model pipeline with preprocessing and random forest classifier."""
    classifier = RandomForestClassifier(random_state=42, class_weight='balanced', n_estimators=100, max_depth=10, n_jobs=-1,min_samples_split=5,min_samples_leaf=2,max_features='sqrt')
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('smote', SMOTE(random_state=42)),
        ('classifier', classifier)
    ])
    return model

def build_xgboost_model(preprocessor):
    """Build a machine learning model pipeline with preprocessing and XGBoost classifier."""
    classifier = XGBClassifier(random_state=42, n_jobs=-1, n_estimators=200, max_depth=6, learning_rate=0.05, eval_metric='logloss',scale_pos_weight=1)
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('smote', SMOTE(random_state=42)),
        ('classifier', classifier)
    ])
    return model

def train_model(model, X_train, y_train):

    """Train the model on the training data."""
    model.fit(X_train, y_train)
    return model
    

 