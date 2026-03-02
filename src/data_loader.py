import os
from dotenv import load_dotenv
from .config import TRAIN_DATA_PATH, TEST_DATA_PATH
import pandas as pd


def load_train_data():
    """Load training data from the specified path."""
    return pd.read_csv(TRAIN_DATA_PATH)
    

def load_test_data():
    """Load test data from the specified path."""
    return pd.read_csv(TEST_DATA_PATH)  