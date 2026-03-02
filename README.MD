This is the modular project created with a vision to demonstrate end to end DS project flow from data loading to prediction.

--Finance Risk Prediction

Overview

This project builds a machine learning system to predict financial risk for individuals based on demographic and financial attributes. The goal is to identify whether a person is likely to be a high financial risk or low financial risk.

The model analyzes features such as age, work experience, profession, house ownership, and other personal information to classify risk.

--Problem Statement

Financial institutions need to evaluate the risk associated with customers before approving loans or financial services. This project uses machine learning models to predict the risk flag (0 = low risk, 1 = high risk) for each individual.

--Dataset

The dataset contains information about individuals including:

- Age
- Experience
- Marital Status
- House Ownership
- Car Ownership
- Profession
- City
- State
- Current Job Years
- Current House Years

Target variable:

- risk_flag

Project Structure

FINANCE_MODULAR_PROJECT
│
├── data
│   ├── train.csv
│   └── test.csv
│
├── src
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── model.py
│   ├── evaluation.py
│   ├── prediction.py
│   └── main.py
│
├── requirements.txt
└── README.md

Machine Learning Models Used

- Logistic Regression
- Random Forest
- XGBoost

The best model is selected based on evaluation metrics.

Evaluation Metrics

Models are evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC AUC

How to Run the Project

1. Clone the repository

git clone https://github.com/yourusername/finance-modular-project.git

2. Navigate to the project folder

cd finance-modular-project

3. Install dependencies

pip install -r requirements.txt

4. Run the project

python src/main.py

Output

The model generates predictions stored in:

test_predictions.csv

Where:

- 0 = Low Risk
- 1 = High Risk

Future Improvements

- Hyperparameter tuning
- Model deployment
- Feature engineering improvements
- Handling class imbalance