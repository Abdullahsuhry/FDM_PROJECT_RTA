from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd

# ------------------------------
# Load saved models & preprocessors
# ------------------------------
# Random Forest model with encoder and preprocessor
rf_bundle = joblib.load('best_rta_model.pkl')
rf_model = rf_bundle['model']
label_encoder = rf_bundle['label_encoder']
preprocessor = rf_bundle['preprocessor']

# Gradient Boosting model (if you saved it)
try:
    gb_bundle = joblib.load('best_gb_model.pkl')
    gb_model = gb_bundle['model']
    use_gb = True
except:
    gb_model = None
    use_gb = False

# ------------------------------
# Flask app
# ------------------------------
app = Flask(__name__)

# Home page with input form
@app.route('/')
def home():
    return render_template('index.html')

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Collect inputs from form
        # Adjust keys to match your dataset features
        data = {
            'Age_band_of_driver': [request.form['Age_band_of_driver']],
            'Sex_of_driver': [request.form['Sex_of_driver']],
            'Educational_level': [request.form['Educational_level']],
            'Vehicle_driver_relation': [request.form['Vehicle_driver_relation']],
            'Driving_experience': [request.form['Driving_experience']],
            'Type_of_vehicle': [request.form['Type_of_vehicle']],
            'Owner_of_vehicle': [request.form['Owner_of_vehicle']],
            'Service_year': [float(request.form['Service_year'])],
            'Number_of_vehicles_involved': [int(request.form['Number_of_vehicles_involved'])],
            'Number_of_casualties': [int(request.form['Number_of_casualties'])],
            'Time_of_day': [request.form['Time_of_day']]
        }

        # Convert to DataFrame
        input_df = pd.DataFrame(data)

        # Preprocess & predict
        rf_prediction = rf_model.predict(input_df)
        rf_result = label_encoder.inverse_transform(rf_prediction)[0]

        # If GradientBoosting is available
        if use_gb and gb_model is not None:
            gb_prediction = gb_model.predict(input_df)
            gb_result = label_encoder.inverse_transform(gb_prediction)[0]
        else:
            gb_result = "Not Available"

        return render_template(
            'result.html',
            rf_prediction=rf_result,
            gb_prediction=gb_result
        )

    except Exception as e:
        return f"Error: {str(e)}"

# ------------------------------
# Run the app
# ------------------------------
if __name__ == '__main__':
    app.run(debug=True)
