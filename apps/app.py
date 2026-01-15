from flask import Flask, send_file, request, jsonify
import joblib
import pandas as pd
import os
from pathlib import Path

app = Flask(__name__)

# Modell laden (apps liegt eine Ebene unter dem Projekt)
model_path = Path(__file__).parent.parent / 'models' / 'bikesharing_model_opt.pkl'
model = joblib.load(model_path)

# Feature-Namen (muss mit dem Trainingsdatensatz übereinstimmen)
FEATURE_NAMES = [
    'temp_c', 'hum_percent', 'windspeed_kmh',
    'weather_2', 'weather_3', 'weather_4',
    'hr_1', 'hr_2', 'hr_3', 'hr_4', 'hr_5', 'hr_6', 'hr_7', 'hr_8', 'hr_9',
    'hr_10', 'hr_11', 'hr_12', 'hr_13', 'hr_14', 'hr_15', 'hr_16', 'hr_17',
    'hr_18', 'hr_19', 'hr_20', 'hr_21', 'hr_22', 'hr_23',
    'mnth_2', 'mnth_3', 'mnth_4', 'mnth_5', 'mnth_6', 'mnth_7', 'mnth_8',
    'mnth_9', 'mnth_10', 'mnth_11', 'mnth_12',
    'workingday', 'holiday'
]

def create_feature_vector(temp, humidity, windspeed, weather, hour, month, workingday, holiday):
    """Erstellt einen Feature-Vektor für die Vorhersage"""
    
    # Basis-DataFrame mit allen Features auf 0
    features = pd.DataFrame(0, index=[0], columns=FEATURE_NAMES)
    
    # Numerische Features
    features['temp_c'] = temp
    features['hum_percent'] = humidity
    features['windspeed_kmh'] = windspeed
    
    # Binäre Features
    features['workingday'] = 1 if workingday == 'Ja' else 0
    features['holiday'] = 1 if holiday == 'Ja' else 0
    
    # Wetter-Dummies (weather_1 ist Referenz)
    if weather != 'Klar':
        weather_map = {
            'Leicht bewölkt': 'weather_2',
            'Leichter Regen/Schnee': 'weather_3',
            'Starker Regen': 'weather_4'
        }
        if weather in weather_map:
            features[weather_map[weather]] = 1
    
    # Stunden-Dummies (hr_0 ist Referenz)
    if hour > 0:
        features[f'hr_{hour}'] = 1
    
    # Monats-Dummies (mnth_1 ist Referenz)
    if month > 1:
        features[f'mnth_{month}'] = 1
    
    return features

@app.route('/')
def index():
    """Serve the HTML dashboard"""
    dashboard_path = Path(__file__).parent / 'bikesharing_dashboard.html'
    return send_file(dashboard_path, mimetype='text/html')

@app.route('/api/predict', methods=['POST'])
def predict():
    """API endpoint for predictions"""
    try:
        data = request.json
        
        # Parameter aus JSON extrahieren
        temp = float(data.get('temp', 20))
        humidity = float(data.get('humidity', 50))
        windspeed = float(data.get('windspeed', 15))
        weather = data.get('weather', 'Klar')
        hour = int(data.get('hour', 12))
        month = int(data.get('month', 6))
        workingday = data.get('workingday', 'Ja')
        holiday = data.get('holiday', 'Nein')
        
        # Feature-Vektor erstellen
        features = create_feature_vector(temp, humidity, windspeed, weather, hour, month, workingday, holiday)
        
        # Vorhersage für aktuelle Stunde
        prediction = model.predict(features)[0]
        prediction = max(0, int(round(prediction)))
        
        # Aufteilung registriert/gelegentlich
        registered = int(prediction * 0.81)
        casual = prediction - registered
        
        # Vorhersagen für alle 24 Stunden
        hourly_predictions = []
        for h in range(24):
            hour_features = create_feature_vector(temp, humidity, windspeed, weather, h, month, workingday, holiday)
            h_pred = model.predict(hour_features)[0]
            hourly_predictions.append(max(0, int(round(h_pred))))
        
        return jsonify({
            'success': True,
            'prediction': prediction,
            'registered': registered,
            'casual': casual,
            'hourly_predictions': hourly_predictions
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)
