import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
import os

def load_and_preprocess(data_path: str = 'data/student_lifestyle_100k.csv'):
    """
    Loads the dataset, performs feature engineering, and applies preprocessing.
    Returns: X_processed (numpy array), y (target), preprocessor (fitted)
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. "
                                "Please place student_lifestyle_100k.csv in the 'data/' folder.")

    print(f"Loading dataset from {data_path}...")
    df = pd.read_csv(data_path)

    # Drop ID column if present
    if 'Student_ID' in df.columns:
        df = df.drop(columns=['Student_ID'])

    # Target (Depression as burnout proxy)
    y = df['Depression'].astype(int)
    X = df.drop(columns=['Depression'])

    print(f"Dataset loaded: {X.shape[0]:,} rows, {X.shape[1]} features")
    print(f"Target distribution:\n{y.value_counts(normalize=True)}")

    # Feature Engineering
    X = X.copy()
    X['study_sleep_ratio'] = X['Study_Hours'] / (X['Sleep_Duration'] + 1e-5)
    X['total_load'] = X['Study_Hours'] + X.get('Social_Media_Hours', 0)
    X['activity_per_study'] = X['Physical_Activity'] / (X['Study_Hours'] + 1e-5)

    # Define categorical and numerical features
    cat_features = ['Gender', 'Department']
    num_features = [col for col in X.columns if col not in cat_features]

    # Preprocessor
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), num_features),
        ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), cat_features)
    ])

    X_processed = preprocessor.fit_transform(X)

    print(f"Preprocessing complete. Final feature shape: {X_processed.shape}")
    return X_processed, y, preprocessor


# For testing
if __name__ == "__main__":
    X, y, preprocessor = load_and_preprocess()
    print("✅ Preprocessing test successful!")