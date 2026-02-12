import pandas as pd
import numpy as np

# Define the ranges for each parameter
temperature_range = (60, 100)
vibration_range = (0, 1)
fuel_level_range = (50, 100)
speed_range = (30, 90)
rpm_range = (1000, 3000)

# Number of rows for the sample data
num_rows = 100

# Generate random data within the given ranges
data = {
    'temperature': np.random.uniform(temperature_range[0], temperature_range[1], num_rows),
    'vibration': np.random.uniform(vibration_range[0], vibration_range[1], num_rows),
    'fuel_level': np.random.uniform(fuel_level_range[0], fuel_level_range[1], num_rows),
    'speed': np.random.uniform(speed_range[0], speed_range[1], num_rows),
    'engine_rpm': np.random.uniform(rpm_range[0], rpm_range[1], num_rows),
    'failure': np.random.choice([0, 1], num_rows)  # Random failure (0 = no failure, 1 = failure)
}

# Create a DataFrame
df = pd.DataFrame(data)

# Save to CSV
df.to_csv('sample_sensor_data.csv', index=False)
print("CSV file created successfully!")
from flask import Flask, render_template, request
import numpy as np
import joblib
import pandas as pd

app = Flask(__name__)

# Load your model
model = joblib.load('predictive_maintenance_model.pkl')

# Manually set feature ranges based on your new conditions
feature_ranges = {
    'temperature': (25, 105),  # Temperature range 25 to 105
    'vibration': (0.18, 0.9),  # Vibration range 0.18 to 0.9
    'fuel_level': (15, 100),   # Fuel level range 15 to 100%
    'speed': (0, 90),          # Speed range 0 to 90
    'engine_rpm': (700, 3000)  # Engine RPM range 700 to 3000
}

# Validate input data based on the specified ranges
def validate_input(input_data):
    messages = []
    for i, (feature, value) in enumerate(zip(feature_ranges.keys(), input_data[0])):
        min_val, max_val = feature_ranges[feature]
        if value < min_val or value > max_val:
            messages.append(f"Warning: {feature} value {value} is out of expected range ({min_val}, {max_val})")
    return messages

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get user inputs from the form
        temperature = float(request.form['temperature'])
        vibration = float(request.form['vibration'])
        fuel_level = float(request.form['fuel_level'])
        speed = float(request.form['speed'])
        engine_rpm = float(request.form['engine_rpm'])

        input_data = np.array([temperature, vibration, fuel_level, speed, engine_rpm]).reshape(1, -1)

        # Validate the input data and get warning messages if any
        warnings = validate_input(input_data)
        warning_message = "<br>".join(warnings) if warnings else ""

        # Predict failure or no failure using the model
        prediction = model.predict(input_data)

        if prediction == 1:
            result = "Warning: Predicted failure, maintenance required!"
            result_class = "failure"
        else:
            result = "No failure predicted, all systems normal."
            result_class = "no-failure"

        return render_template('index.html', prediction_result=f"{result}<br>{warning_message}",
                               temperature=temperature, vibration=vibration,
                               fuel_level=fuel_level, speed=speed, engine_rpm=engine_rpm,
                               result_class=result_class)

    except Exception as e:
        return render_template('index.html', prediction_result=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)
