import gradio as gr
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import traceback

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

# Modell laden
import joblib

try:
    reg_model = joblib.load("../models/bikesharing_model_opt.pkl")
    print("✅ Modell erfolgreich geladen!")
    print("Modell-Typ:", type(reg_model))

    assert hasattr(reg_model, "predict"), "Geladenes Objekt ist kein Modell!"

    print("Anzahl Features im Modell:", reg_model.n_features_in_)
    print("Anzahl FEATURE_NAMES:", len(FEATURE_NAMES))

except FileNotFoundError:
    print("❌ FEHLER: bikesharing_model_opt.pkl nicht gefunden!")
    print("📁 Aktuelles Verzeichnis:", os.getcwd())
    reg_model = None
    
    # Debug-Info
    if hasattr(reg_model, 'coef_'):
        print(f"Anzahl Features im Modell: {len(reg_model.coef_)}")
        print(f"Anzahl Features in FEATURE_NAMES: {len(FEATURE_NAMES)}")
        if len(reg_model.coef_) != len(FEATURE_NAMES):
            print("⚠️ WARNUNG: Anzahl stimmt nicht überein!")

except Exception as e:
    print(f"❌ FEHLER beim Laden: {e}")
    reg_model = None


def create_feature_vector(temp, humidity, windspeed, weather, hour, month, workingday, holiday):
    """Erstellt einen Feature-Vektor für die Vorhersage"""
    
    # Basis-DataFrame mit allen Features auf 0
    features = pd.DataFrame(0, index=[0], columns=FEATURE_NAMES)
    
    # Numerische Features
    features['temp_c'] = temp
    features['hum_percent'] = humidity
    features['windspeed_kmh'] = windspeed
    
    # Binäre Features
    features['workingday'] = 1 if workingday == "Ja" else 0
    features['holiday'] = 1 if holiday == "Ja" else 0
    
    # Wetter-Dummies (weather_1 ist Referenz)
    if weather != "Klar":
        weather_map = {
            "Leicht bewölkt": "weather_2",
            "Leichter Regen/Schnee": "weather_3",
            "Starker Regen": "weather_4"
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

def update_predictions(temp, humidity, windspeed, weather, hour, month, workingday, holiday):
    """Aktualisiert die Vorhersage und das Tagesdiagramm"""
    try:
        if reg_model is None:
            return "❌ Modell nicht geladen", None

        # Vorhersage für die aktuelle Stunde
        features = create_feature_vector(
            temp, humidity, windspeed,
            weather, hour, month,
            workingday, holiday
        )
        
        prediction = reg_model.predict(features)[0]
        prediction = max(0, int(round(prediction)))

        registered = int(prediction * 0.81)
        casual = prediction - registered

        result_text = f"""
        ## 🚴 Vorhersage für {int(hour)}:00 Uhr: **{prediction} Fahrradausleihen**
        **Aufschlüsselung:**
        - 📋 Registrierte Nutzer: {registered}
        - 👤 Gelegenheitsnutzer: {casual}
        """

        # Erstelle Tagesverlauf-Diagramm für alle 24 Stunden
        hours = range(0, 24)
        predictions = []
        
        for h in hours:
            features = create_feature_vector(temp, humidity, windspeed, weather, h, month, workingday, holiday)
            pred = reg_model.predict(features)[0]
            predictions.append(max(0, pred))
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=list(hours),
            y=predictions,
            mode='lines+markers',
            name='Vorhersage',
            line=dict(color='#764ba2', width=3),
            marker=dict(size=8),
            fill='tozeroy',
            fillcolor='rgba(118, 75, 162, 0.1)'
        ))
        
        # Markiere die aktuelle Stunde
        fig.add_trace(go.Scatter(
            x=[hour],
            y=[predictions[int(hour)]],
            mode='markers',
            name='Aktuelle Stunde',
            marker=dict(size=12, color='#f093fb', symbol='star')
        ))
        
        fig.update_layout(
            title="Tagesverlauf: Vorhergesagte Ausleihen pro Stunde",
            xaxis_title="Uhrzeit",
            yaxis_title="Vorhergesagte Ausleihen",
            template="plotly_white",
            height=500,
            hovermode='x unified',
            yaxis=dict(range=[0, 800])
        )
        
        return result_text, fig

    except Exception as e:
        print(traceback.format_exc())
        return f"❌ Fehler: {e}", None


def create_temperature_chart(temp, humidity, windspeed, weather, hour, month, workingday, holiday):
    """Temperatur-Einfluss visualisieren"""
    temps = range(0, 42, 2)
    predictions = []
    
    for t in temps:
        features = create_feature_vector(t, humidity, windspeed, weather, hour, month, workingday, holiday)
        pred = reg_model.predict(features)[0]
        predictions.append(max(0, pred))
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(temps),
        y=predictions,
        mode='lines+markers',
        name='Vorhersage',
        line=dict(color='#667eea', width=3),
        marker=dict(size=8)
    ))
    
    fig.update_layout(
        title="Einfluss der Temperatur",
        xaxis_title="Temperatur (°C)",
        yaxis_title="Vorhergesagte Ausleihen",
        template="plotly_white",
        height=400
    )
    
    return fig

def create_hour_chart(temp, humidity, windspeed, weather, hour, month, workingday, holiday):
    """Stunden-Verlauf visualisieren"""
    hours = range(0, 24)
    predictions = []
    
    for h in hours:
        features = create_feature_vector(temp, humidity, windspeed, weather, h, month, workingday, holiday)
        pred = reg_model.predict(features)[0]
        predictions.append(max(0, pred))
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(hours),
        y=predictions,
        mode='lines+markers',
        name='Vorhersage',
        line=dict(color='#764ba2', width=3),
        marker=dict(size=8),
        fill='tozeroy',
        fillcolor='rgba(118, 75, 162, 0.1)'
    ))
    
    fig.update_layout(
        title="Tagesverlauf (24 Stunden)",
        xaxis_title="Uhrzeit",
        yaxis_title="Vorhergesagte Ausleihen",
        template="plotly_white",
        height=400
    )
    
    return fig

def create_weather_chart(temp, humidity, windspeed, weather, hour, month, workingday, holiday):
    """Wetter-Einfluss visualisieren"""
    weather_conditions = ["Klar", "Leicht bewölkt", "Leichter Regen/Schnee", "Starker Regen"]
    predictions = []
    
    for w in weather_conditions:
        features = create_feature_vector(temp, humidity, windspeed, w, hour, month, workingday, holiday)
        pred = reg_model.predict(features)[0]
        predictions.append(max(0, pred))
    
    colors = ['#667eea', '#764ba2', '#f093fb', '#4facfe']
    
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=weather_conditions,
        y=predictions,
        marker_color=colors,
        text=[f"{int(p)}" for p in predictions],
        textposition='auto'
    ))
    
    fig.update_layout(
        title="Einfluss der Wetterlage",
        xaxis_title="Wetterlage",
        yaxis_title="Vorhergesagte Ausleihen",
        template="plotly_white",
        height=400
    )
    
    return fig

def create_feature_vector(temp, humidity, windspeed, weather, hour, month, workingday, holiday):
    """Erstellt einen Feature-Vektor für die Vorhersage"""
    
    # Basis-DataFrame mit allen Features auf 0
    features = pd.DataFrame(0, index=[0], columns=FEATURE_NAMES)
    
    # Numerische Features
    features['temp_c'] = temp
    features['hum_percent'] = humidity
    features['windspeed_kmh'] = windspeed
    
    # Binäre Features
    features['workingday'] = 1 if workingday == "Ja" else 0
    features['holiday'] = 1 if holiday == "Ja" else 0
    
    # Wetter-Dummies (weather_1 ist Referenz)
    if weather != "Klar":
        weather_map = {
            "Leicht bewölkt": "weather_2",
            "Leichter Regen/Schnee": "weather_3",
            "Starker Regen": "weather_4"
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

# Gradio Interface
with gr.Blocks(title="Bikesharing Vorhersage", theme=gr.themes.Soft()) as app:
    
    gr.Markdown("""
    # 🚴 Bikesharing Vorhersage-Tool
    ### Basierend auf dem trainierten linearen Regressionsmodell
    
    Passe die Parameter an, um die Vorhersage in Echtzeit zu sehen.
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### ⚙️ Parameter einstellen")
            
            temp = gr.Slider(
                minimum=0, maximum=41, value=20, step=1,
                label="🌡️ Temperatur (°C)"
            )
            
            humidity = gr.Slider(
                minimum=0, maximum=100, value=50, step=1,
                label="💧 Luftfeuchtigkeit (%)"
            )
            
            windspeed = gr.Slider(
                minimum=0, maximum=67, value=15, step=1,
                label="🌬️ Windgeschwindigkeit (km/h)"
            )
            
            weather = gr.Dropdown(
                choices=["Klar", "Leicht bewölkt", "Leichter Regen/Schnee", "Starker Regen"],
                value="Klar",
                label="🌤️ Wetterlage"
            )
            
            hour = gr.Slider(
                minimum=0, maximum=23, value=12, step=1,
                label="🕐 Uhrzeit (Stunde)"
            )
            
            month = gr.Slider(
                minimum=1, maximum=12, value=6, step=1,
                label="📅 Monat"
            )
            
            workingday = gr.Radio(
                choices=["Ja", "Nein"],
                value="Ja",
                label="💼 Arbeitstag?"
            )
            
            holiday = gr.Radio(
                choices=["Ja", "Nein"],
                value="Nein",
                label="🎉 Feiertag?"
            )
        
        with gr.Column(scale=2):
            result_text = gr.Markdown("### 🚴 Vorhersage\nStelle die Parameter ein, um die Vorhersage zu sehen")
            hour_chart = gr.Plot(label="Tagesverlauf")
    
    # Event Handler für alle Eingaben - dynamisches Update
    inputs_list = [temp, humidity, windspeed, weather, hour, month, workingday, holiday]
    
    for input_elem in inputs_list:
        input_elem.change(
            fn=update_predictions,
            inputs=inputs_list,
            outputs=[result_text, hour_chart]
        )
    
    gr.Markdown("""
    ---
    **Hinweise:**
    - Das Modell basiert auf historischen Daten aus Washington D.C.
    - R² (Test): 0.622 | MAE: 78.2 Fahrräder
    - Die Vorhersagen sind Schätzungen und können von tatsächlichen Werten abweichen
    """)

# App starten
if __name__ == "__main__":
    app.launch(share=False)