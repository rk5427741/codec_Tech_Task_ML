import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib

data = pd.read_csv('transportation_sensor_data.csv')

print(data.head())

data.fillna(data.median(), inplace=True)

data.dropna(inplace=True)

X = data[['temperature', 'vibration', 'fuel_level', 'speed', 'engine_rpm']]  
y = data['failure']  

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

plt.figure(figsize=(6, 6))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues',
            xticklabels=['No Failure', 'Failure'], yticklabels=['No Failure', 'Failure'])
plt.title('Confusion Matrix')
plt.ylabel('True Labels')
plt.xlabel('Predicted Labels')
plt.show()

importances = model.feature_importances_
features = X.columns
feature_importance = pd.DataFrame({'feature': features, 'importance': importances})
feature_importance = feature_importance.sort_values(by='importance', ascending=False)

plt.figure(figsize=(8, 6))
sns.barplot(x='importance', y='feature', data=feature_importance)
plt.title('Feature Importance')
plt.show()

joblib.dump(model, 'predictive_maintenance_model.pkl')

loaded_model = joblib.load('predictive_maintenance_model.pkl')

feature_ranges = {
    'temperature': (data['temperature'].min(), data['temperature'].max()),
    'vibration': (data['vibration'].min(), data['vibration'].max()),
    'fuel_level': (data['fuel_level'].min(), data['fuel_level'].max()),
    'speed': (data['speed'].min(), data['speed'].max()),
    'engine_rpm': (data['engine_rpm'].min(), data['engine_rpm'].max())
}

def validate_input(input_data):
    for i, (feature, value) in enumerate(zip(features, input_data[0])):
        min_val, max_val = feature_ranges[feature]
        if value < min_val or value > max_val:
            print(f"Warning: {feature} value {value} is out of expected range ({min_val}, {max_val})!")
            return False
    return True

def get_user_input():
    print("Enter the current sensor values:")
    
    temperature = float(input("Temperature (°C): "))
    vibration = float(input("Vibration (m/s²): "))
    fuel_level = float(input("Fuel Level (%): "))
    speed = float(input("Speed (km/h): "))
    engine_rpm = float(input("Engine RPM: "))
    
    return np.array([temperature, vibration, fuel_level, speed, engine_rpm]).reshape(1, -1)

current_sensor_data = get_user_input()

if validate_input(current_sensor_data):
    
    prediction = loaded_model.predict(current_sensor_data)
    if prediction == 1:
        print("Warning: Predicted failure, maintenance required!")
    else:
        print("No failure predicted, all systems normal.")
else:
    print("Input values are out of the valid range, maintenance Needed.")
