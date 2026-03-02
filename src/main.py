from .data_loader import load_test_data, load_train_data
from .preprocessing import build_preprocessor , split_features_target, split_train_validation, prepare_test_features
from .model import build_model,build_xgboost_model,build_random_forest_model, train_model
from .prediction import generate_predictions
from .evaluation import evaluate_model

def run_pipeline():
    # Load data
    print("Loading data...")
    df_train = load_train_data()
    df_test = load_test_data()

    # Split train data into features and target
    print("Preprocessing data...")
    X ,y = split_features_target(df_train)

    # Build preprocessor
    print("Building preprocessor...")
    preprocessor = build_preprocessor(X)

    # split into Train and validation sets
    print("Splitting data into training and validation sets...")
    X_train, X_val, y_train, y_val = split_train_validation(X, y)

    print(f"Training set size: {X_train.shape[0]} samples")
    print(f"Validation set size: {X_val.shape[0]} samples")

    # build and Train model
    print("Training model...")
    
    models = {
        'Logistic Regression': build_model(preprocessor),
        'Random Forest': build_random_forest_model(preprocessor),
        'XGBoost': build_xgboost_model(preprocessor)
    }

    best_model = None
    best_score = 0

    for name, model in models.items():
        print(f"\n=================================")
        print(f"Model: {name}")
        print(f"=================================")

        trained_model = train_model(model, X_train, y_train)

        print("Evaluating model...")
        accuracy,roc_auc , report = evaluate_model(trained_model, X_val, y_val)

        if roc_auc > best_score:
            best_score = roc_auc
            best_model = trained_model

    # Prepare test feature
    print("Preparing test features...")
    X_test= prepare_test_features(df_test)
    print(f"Test set size: {X_test.shape[0]} samples")

    # Generate predictions
    print("Generating predictions...")
    predictions_path = generate_predictions(trained_model, X_test)
    print(f"Predictions saved to: {predictions_path}")


if __name__ == "__main__":
    run_pipeline()
   