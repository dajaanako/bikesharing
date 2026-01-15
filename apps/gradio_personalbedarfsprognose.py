# Aufruf über das Terminal: python gradio_personalbedarfsprognose.py

# Importe der benötigten Bibliotheken
import requests
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
import gradio as gr
from typing import Dict, Any
import joblib
from datetime import datetime

# Konfiguration API-Schlüssel und Modellpfad
API_KEY = "3cf13cd231b1ce549ad1e116895bff37"
MODEL_PATH = "../models/bikesharing_model_opt.pkl"

# Modell laden (einmalig beim Start)
try:
    model = joblib.load(MODEL_PATH)
    print(f"✓ Modell erfolgreich geladen von {MODEL_PATH}")
except FileNotFoundError:
    print(f"⚠ WARNUNG: Modell nicht gefunden unter {MODEL_PATH}")
    print("Bitte trainieren Sie zuerst das Modell und speichern Sie es mit:")
    print("joblib.dump(model, 'bikesharing_model_opt.pkl')")
    model = None

# Feature-Liste (muss exakt die Reihenfolge der Features wie im Training haben)
features = [
    "temp_c", "hum_percent", "windspeed_kmh",
    "weather_2", "weather_3", "weather_4",
    "hr_1", "hr_2", "hr_3", "hr_4", "hr_5", "hr_6", "hr_7", "hr_8", "hr_9", "hr_10", "hr_11", "hr_12", 
    "hr_13", "hr_14", "hr_15", "hr_16", "hr_17", "hr_18", "hr_19", "hr_20", "hr_21", "hr_22", "hr_23",
    "mnth_2", "mnth_3", "mnth_4", "mnth_5", "mnth_6", "mnth_7", "mnth_8", "mnth_9", "mnth_10", "mnth_11", "mnth_12",
    "workingday", "holiday"
]

# Wochentag-Mapping für Ausgabe
WOCHENTAGE = {
    0: "Montag",
    1: "Dienstag",
    2: "Mittwoch",
    3: "Donnerstag",
    4: "Freitag",
    5: "Samstag",
    6: "Sonntag"
}

# Funktion zum Abrufen der Wetterdaten
def wetterdaten_abrufen(stadt: str) -> pd.DataFrame:
    """Ruft 5-Tages-Wettervorhersage von OpenWeatherMap API ab"""
    url = f"https://api.openweathermap.org/data/2.5/forecast?q={stadt}&appid={API_KEY}&units=metric&lang=de"
    
    # API-Anfrage
    try:
        response = requests.get(url)
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.RequestException as e:
        raise Exception(f"Fehler beim Abrufen der Wetterdaten: {str(e)}")
    
    # Überprüfen auf API-Fehler
    if data.get("cod") != "200":
        raise Exception(f"API-Fehler: {data.get('message', 'Unbekannter Fehler')}")
    
    # Vorhersagedaten extrahieren
    vorhersage = []
    for eintrag in data["list"]:
        dt = datetime.strptime(eintrag["dt_txt"], "%Y-%m-%d %H:%M:%S")
        vorhersage.append({
            "datum": eintrag["dt_txt"][:10],
            "stunde": dt.hour,
            "wochentag": dt.weekday(),
            "monat": dt.month,
            "temp_c": eintrag["main"]["temp"],  
            "hum_percent": eintrag["main"]["humidity"], 
            "windspeed_kmh": eintrag["wind"]["speed"] * 3.6,  # Umrechnung m/s in km/h
            "weather_id": eintrag["weather"][0]["id"]
        })
    
    # In DataFrame umwandeln
    return pd.DataFrame(vorhersage)

# Feature-Erweitungsfunktion 
def features_erstellen(df: pd.DataFrame) -> pd.DataFrame:
    """Erstellt alle benötigten Features für das Modell"""
    df_features = df.copy()
    
    # Wetter-Features (One-Hot Encoding)
    # weather_id Mapping aus OpenWeatherMap in Modellstruktur:
        # 1xx-2xx (Gewitter) -> weather_4
        # 3xx-5xx (Regen/Schnee) -> weather_3
        # 7xx-8xx (Nebel/Wolken) -> weather_2
        # 800 (Clear) -> Referenzkategorie (alle 0)
    
    # Wetterkategorien einordnen: https://openweathermap.org/weather-conditions (One-Hot, weather_1 ist Referenz)
    df_features["weather_2"] = (
        ((df_features["weather_id"] >= 701) & (df_features["weather_id"] <= 781)) | 
        ((df_features["weather_id"] >= 801) & (df_features["weather_id"] <= 804))
    ).astype(int)
    
    df_features["weather_3"] = (
        ((df_features["weather_id"] >= 300) & (df_features["weather_id"] <= 531)) |
        ((df_features["weather_id"] >= 600) & (df_features["weather_id"] <= 622))
    ).astype(int)
    
    df_features["weather_4"] = (
        (df_features["weather_id"] >= 200) & (df_features["weather_id"] <= 232)
    ).astype(int)

    # Feiertags-Feature (Annahme: keine Feiertage in Vorhersagedaten)
    df_features["holiday"] = 0
    
    # Arbeits-Tages-Feature: Montag=0 bis Freitag=4 sind Arbeitstage
    df_features["workingday"] = (
        (df_features["wochentag"] >= 0) & (df_features["wochentag"] <= 4)
    ).astype(int)
    
    # Stunden-Features (One-Hot, Stunde 0 ist Referenz)
    for h in range(1, 24):
        df_features[f"hr_{h}"] = (df_features["stunde"] == h).astype(int)
    
    # Monats-Features (One-Hot, Januar=1 ist Referenz)
    for m in range(2, 13):
        df_features[f"mnth_{m}"] = (df_features["monat"] == m).astype(int)
    
    # Erweiterte DataFrame zurückgeben
    return df_features

# Personalbedarf Berechnungsfunktion
def personalbedarf_berechnen(stadt: str) -> pd.DataFrame:
    """Berechnet Personalbedarf basierend auf Wettervorhersage"""
    if model is None:
        raise Exception("Modell nicht geladen. Bitte trainieren Sie zuerst das Modell.")
    
    # Wetterdaten abrufen
    df_vorhersage = wetterdaten_abrufen(stadt)
    
    # Features erweitern
    df_mit_features = features_erstellen(df_vorhersage)
    
    # String-Konvertierung der Spaltennamen für Konsistenz
    df_mit_features.columns = [str(c) for c in df_mit_features.columns]
    
    # Prüfe fehlende Features (jetzt mit String-Namen)
    missing_features = set(features) - set(df_mit_features.columns)
    if missing_features:
        raise Exception(f"Fehlende Features: {missing_features}")
    
    # Reihenfolge der Features anpassen, damit sie mit dem Modell übereinstimmt
    X_vorhersage = df_mit_features.reindex(
        columns=model.feature_names_in_,
        fill_value=0
    )
    
    # Vorhersage durchführen -> Modell wird hier genutzt, um Kundenanzahl zu prognostizieren
    y_pred = model.predict(X_vorhersage)
    
    # Negative Werte auf 0 setzen, da Kundenanzahl nicht negativ sein kann
    df_vorhersage["cnt_pred"] = np.maximum(y_pred, 0)
    
    # Nach Datum aggregieren, um tägliche Werte zu erhalten (ursprünglich stündliche Vorhersagen)
    df_taeglich = df_vorhersage.groupby("datum").agg({
        "wochentag": "first",
        "temp_c": "mean",
        "hum_percent": "mean",
        "windspeed_kmh": "mean",
        "cnt_pred": "sum"  # Summe der stündlichen Vorhersagen
    }).reset_index()
    
    # Wochentag-Namen hinzufügen
    df_taeglich["wochentag_name"] = df_taeglich["wochentag"].map(WOCHENTAGE)
    
    # Personalbedarf berechnen (1 Mitarbeiter pro 25 Kunden)
    df_taeglich["staff_required"] = np.ceil(df_taeglich["cnt_pred"] / 25).astype(int)
    
    # Werte runden
    df_taeglich["temp_c"] = df_taeglich["temp_c"].round(1)
    df_taeglich["hum_percent"] = df_taeglich["hum_percent"].round(0).astype(int)
    df_taeglich["windspeed_kmh"] = df_taeglich["windspeed_kmh"].round(1)
    df_taeglich["cnt_pred"] = df_taeglich["cnt_pred"].round(0).astype(int)
    
    # Spalten neu ordnen
    df_taeglich = df_taeglich[[
        "datum", "wochentag_name", "temp_c", "hum_percent", 
        "windspeed_kmh", "cnt_pred", "staff_required"
    ]]
    
    return df_taeglich

# FastAPI Anwendung erstellen
app = FastAPI(title="Personalbedarf-Vorhersage API", version="1.0")

# API Startseite
@app.get("/")
def startseite():
    """API Startseite"""
    return {
        "nachricht": "Personalbedarf-Vorhersage API (Lineares Modell)",
        "modell_status": "geladen" if model is not None else "nicht geladen",
        "endpunkte": {
            "/staff_forecast": "Personalvorhersage für eine Stadt (Parameter: city)"
        }
    }

# Personalvorhersage Endpunkt
@app.get("/staff_forecast")
def staff_forecast_api(city: str) -> Dict[str, Any]:
    """
    Personalvorhersage basierend auf Wettervorhersagen
    
    Args:
        city: Name der Stadt (z.B. 'Berlin', 'München')
    
    Returns:
        JSON mit Vorhersagedaten einschließlich Personalbedarf
    """
    try:
        df_ergebnis = personalbedarf_berechnen(city)
        
        return {
            "stadt": city.title(),
            "vorhersage": df_ergebnis.to_dict(orient="records"),
            "zusammenfassung": {
                "gesamt_tage": len(df_ergebnis),
                "durchschn_personal": float(df_ergebnis["staff_required"].mean().round(1)),
                "max_personal": int(df_ergebnis["staff_required"].max()),
                "min_personal": int(df_ergebnis["staff_required"].min()),
                "gesamt_kunden_erwartet": int(df_ergebnis["cnt_pred"].sum())
            }
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# Gradio Interface nach Button-Klick
def gradio_personalvorhersage(stadt: str) -> pd.DataFrame:
    """Gradio-Wrapper für Personalvorhersage"""

    # Eingabevalidierung
    if not stadt or stadt.strip() == "":
        return pd.DataFrame({"Fehler": ["Bitte geben Sie einen Stadtnamen ein"]})
    
    # Aufruf der Berechnungsfunktion und Formatierung der Ausgabe
    try:
        df_ergebnis = personalbedarf_berechnen(stadt)
        df_ergebnis = df_ergebnis.rename(columns={
            "datum": "Datum",
            "wochentag_name": "Wochentag",
            "temp_c": "Temperatur (°C)",
            "hum_percent": "Luftfeuchtigkeit (%)",
            "windspeed_kmh": "Wind (km/h)",
            "cnt_pred": "Kunden (erwartet)",
            "staff_required": "Personal benötigt"
        })
        return df_ergebnis
    except Exception as e:
        return pd.DataFrame({"Fehler": [str(e)]})

# Komplettes Gradio Interface erstellen
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 🌤️ Wetterbasierte Personalbedarfsprognose auf Basis eines Bikesharing-Regressionsmodells 🚲
        Geben Sie eine Stadt ein, um die Personalbedarfsprognose basierend auf der Wettervorhersage zu erhalten.
        Das Modell nutzt ein **lineares Regressionsmodell** für präzise Vorhersagen.
        """
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            pass
        with gr.Column(scale=2):
            stadt_input = gr.Textbox(
                label="Stadt eingeben",
                placeholder="z.B. Berlin, München, Hamburg...",
                value="Stuttgart"
            )
            submit_btn = gr.Button("Vorhersage berechnen", variant="primary")
        with gr.Column(scale=1):
            pass
    
    # Leerer DataFrame als Platzhalter, damit die Tabelle korrekt formatiert wird (Spaltenbreite, Headerbenennung)
    leerer_df = pd.DataFrame([{
        "Datum": "",
        "Wochentag": "",
        "Temperatur (°C)": "",
        "Luftfeuchtigkeit (%)": "",
        "Wind (km/h)": "",
        "Kunden (erwartet)": "",
        "Personal benötigt": ""
    }])

    # Ausgabe-Tabelle definieren, unter anderem Formatierung der Spaltenbreiten
    output_table = gr.Dataframe(
        value=leerer_df,
        headers=list(leerer_df.columns),
        label="Personalbedarfsprognose für die kommenden 5 Tage",
        wrap=True,
        column_widths=[
            "100px",  # Datum
            "120px",  # Wochentag
            "140px",  # Temperatur
            "200px",  # Luftfeuchtigkeit
            "120px",  # Wind
            "130px",  # Kunden
            "130px"   # Personal
        ]
    )
    
    # Button-Klick Event und aufrufen der Funktion gradio_personalvorhersage
    submit_btn.click(
        fn=gradio_personalvorhersage,
        inputs=stadt_input,
        outputs=output_table
    )

# Hauptprogramm: Starte FastAPI Server mit Gradio Interface
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "gradio":
        demo.launch(share=False)
    else:
        import uvicorn
        print("FastAPI Server wird gestartet...")
        print("Zugriff auf Gradio unter: http://localhost:8000/gradio")
        
        app = gr.mount_gradio_app(app, demo, path="/gradio")
        uvicorn.run(app, host="0.0.0.0", port=8000)