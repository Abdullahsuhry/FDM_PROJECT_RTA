import os
import numpy as np
import pandas as pd
from flask import Flask, render_template, request
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

# =====================================================
# 1️⃣ Auto-load & preprocess dataset (path set inside code)
# =====================================================
DATA_PATH = r"C:\Users\abdul\OneDrive\Desktop\auto1\FDM_DATASETS\Models\data\RTA_Dataset.csv"

def load_and_preprocess():
    # Load dataset automatically
    df = pd.read_csv(DATA_PATH)
    target = 'Accident_severity'
    X = df.drop(columns=[target])
    y = df[target]

    # Replace missing/unknown values
    X = X.replace(['na', 'unknown', 'Unknown', ''], np.nan)
    y = y.replace(['na', 'unknown', 'Unknown', ''], np.nan)

    # Drop rows with missing target
    mask = ~y.isnull()
    X, y = X[mask], y[mask]

    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

    # Handle Time column
    if 'Time' in X.columns:
        X_time = pd.to_datetime(X['Time'], errors='coerce')
        X['Hour'] = X_time.dt.hour
        X['Minute'] = X_time.dt.minute
        X['Time_of_day'] = pd.cut(X_time.dt.hour,
                                  bins=[0, 6, 12, 18, 24],
                                  labels=['Night', 'Morning', 'Afternoon', 'Evening'],
                                  include_lowest=True)
        X.drop(columns=['Time'], inplace=True)
        numerical_cols += ['Hour', 'Minute']
        categorical_cols += ['Time_of_day']

    # Preprocessing pipeline
    num_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    cat_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer([
        ('num', num_transformer, numerical_cols),
        ('cat', cat_transformer, categorical_cols)
    ])

    # Encode target
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    return X, y_encoded, preprocessor, label_encoder