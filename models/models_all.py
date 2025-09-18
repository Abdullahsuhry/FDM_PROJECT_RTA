from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, classification_report
import joblib
import pandas as pd

# -------------------- Training: RandomForest --------------------
def train_random_forest(X_train, X_test, y_train, y_test, preprocessor, label_encoder):
    rf_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('feature_selector', SelectKBest(f_classif, k=50)),
        ('classifier', RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight='balanced',
            max_depth=10
        ))
    ])

    rf_pipeline.fit(X_train, y_train)
    y_pred = rf_pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print("\n🔹 RandomForest Results")
    print("Accuracy:", acc)
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

    save_model({'model': rf_pipeline, 'label_encoder': label_encoder},
               'random_forest_model.pkl')
    print("✅ RandomForest model saved as random_forest_model.pkl")

    return rf_pipeline


# -------------------- Training: GradientBoosting --------------------
def train_gradient_boosting(X_train, X_test, y_train, y_test, preprocessor, label_encoder):
    gb_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('feature_selector', SelectKBest(f_classif, k=50)),
        ('classifier', GradientBoostingClassifier(
            n_estimators=100,
            random_state=42,
            max_depth=5,
            subsample=0.8
        ))
    ])

    gb_pipeline.fit(X_train, y_train)
    y_pred = gb_pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print("\n🔹 GradientBoosting Results")
    print("Accuracy:", acc)
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

    save_model({'model': gb_pipeline, 'label_encoder': label_encoder},
               'gradient_boosting_model.pkl')
    print("✅ GradientBoosting model saved as gradient_boosting_model.pkl")

    return gb_pipeline


# -------------------- Save / Load Helpers --------------------
def save_model(obj, filename):
    joblib.dump(obj, filename)

def load_model(filename):
    return joblib.load(filename)


# -------------------- Prediction Helper --------------------
def predict_new(model_file: str, new_data: pd.DataFrame):
    """
    Load a saved model and predict on new data.
    new_data should be a pandas DataFrame with the SAME columns as the training set.
    """
    bundle = load_model(model_file)
    model = bundle['model']
    label_encoder = bundle['label_encoder']

    predictions = model.predict(new_data)
    decoded = label_encoder.inverse_transform(predictions)

    return decoded
