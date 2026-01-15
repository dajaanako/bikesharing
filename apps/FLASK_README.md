# Flask & Gradio Web Apps - Fahrradverleih Vorhersage

## Zwei Interfaces zur Auswahl

Dieses Projekt bietet zwei verschiedene Web-Interfaces für die Bike-Sharing Vorhersage:

### 1. **Flask Web App** (modernes Dashboard)
- Reaktives HTML/CSS/JavaScript Interface
- Chart.js für Visualisierung
- REST API Backend
- Ideal für Production und Browser-Nutzung

### 2. **Gradio App** (interaktive ML-App)
- Einfaches Python-basiertes Interface
- Automatisch generiert aus Code
- Perfekt zum Testen und Demonstrieren
- Gute Zugänglichkeit

## Setup und Ausführung

### 1. Abhängigkeiten installieren

```bash
pip install flask gradio joblib pandas scikit-learn plotly
```

Oder wenn Sie `pyproject.toml` verwenden (aus Hauptverzeichnis):
```bash
pip install -e .
```

### 2a. Flask-App starten

Aus dem `apps` Verzeichnis:
```bash
cd apps
python app.py
```

Dann öffnen Sie: `http://localhost:5000`

### 2b. Gradio-App starten

Aus dem `apps` Verzeichnis:
```bash
cd apps
python gradio_bikesharing_app.py
```

Die App wird dann auf einer lokalen URL angezeigt (z.B. `http://127.0.0.1:7860`)

## Funktionalität

Beide Apps ermöglichen Ihnen:

- **Temperatur, Luftfeuchtigkeit, Windgeschwindigkeit** mit Schiebereglern einstellen
- **Wetterbedingung** auswählen (Klar, Leicht bewölkt, Regen, Starker Regen)
- **Tageszeit** (0-23 Uhr) und **Monat** (1-12) einstellen
- **Arbeitstag / Feiertag** Flaggen setzen
- **Sofort Vorhersage berechnen** mit dem trainierten ML-Modell
- **24-Stunden-Vorhersage** visualisieren
- **Ergebnisse anzeigen**: Gesamtvorhersage, registrierte Nutzer, gelegentliche Nutzer

## Architektur

### Flask App

```
app.py (Flask Server)
  ├── Lädt das trainierte Modell (../../models/bikesharing_model_opt.pkl)
  ├── Route: GET / → Serviert HTML Dashboard
  └── Route: POST /api/predict → Berechnet Vorhersagen
       └── Feature-Vektor-Erstellung basierend auf Benutzereingaben
       └── Rückgabe: JSON mit Vorhersagen für aktuelle + alle 24 Stunden

templates/dashboard.html (Frontend)
  ├── Responsive HTML/CSS/JavaScript
  ├── Echtzeit-Schieberegler mit Werttanzeige
  ├── Chart.js für Visualisierung
  └── Fetch-API für Kommunikation mit Flask Backend
```

### Gradio App

```
gradio_bikesharing_app.py
  ├── Lädt das trainierte Modell (../../models/bikesharing_model_opt.pkl)
  ├── Definiert Eingabe-Sliders und Dropdowns
  ├── update_predictions() Funktion berechnet Vorhersagen
  ├── Erzeugt Plotly-Charts mit update_predictions()
  └── Gradio Interface rendert automatisch UI
```

## Modell-Informationen

- **Features**: 42 Features (Temperatur, Luftfeuchtigkeit, Windspeed, Wetter-Dummies, Stunden-Dummies, Monats-Dummies, Arbeitstag, Feiertag)
- **Algorithmus**: Lineare Regression (scikit-learn)
- **Performance**: R² = 0.622, MAE ≈ 78 Fahrräder
- **Trainingsdaten**: 17.379 stündliche Beobachtungen aus Washington D.C.

## Dateistruktur

```
final_project/
├── apps/
│   ├── app.py                          # Flask Server
│   ├── gradio_bikesharing_app.py       # Gradio Web App
│   ├── templates/
│   │   └── dashboard.html              # Flask: Web-Dashboard (Frontend)
│   ├── bike_rental_dashboard.html      # Alt: Statisches Dashboard
│   └── README.md                       # Diese Datei
├── models/
│   └── bikesharing_model_opt.pkl       # Trainiertes Modell
├── notebooks/
│   └── draft-analysis_bikesharing.ipynb  # Analyse & Training
└── pyproject.toml                      # Abhängigkeiten
```

## Troubleshooting

**Problem**: Port 5000 ist bereits in Verwendung (Flask)
```bash
python app.py --port 5001
```

### Problem**: Modell wird nicht gefunden
- Stellen Sie sicher, dass `models/bikesharing_model_opt.pkl` im Hauptverzeichnis existiert
- Überprüfen Sie, dass Sie aus dem `apps`-Verzeichnis oder vom richtigen Pfad starten

**Problem**: Module nicht gefunden
- Führen Sie `pip install -e .` vom Hauptprojektverzeichnis aus

## Welche App sollte ich verwenden?

| Kriterium | Flask | Gradio |
|-----------|-------|--------|
| **Optik** | Modern, professionell | Einfach, funktional |
| **Performance** | Schnell, optimal | Ganz gut |
| **Customization** | Sehr flexibel | Begrenzt |
| **Deployment** | Einfach (z.B. Heroku) | Einfach (z.B. HuggingFace) |
| **Entwicklung** | Mehr Code | Weniger Code |
| **Ideal für** | Produktive Apps | Prototypen, Demos |

Beide Apps nutzen dasselbe trainierte Modell und Vorhersage-Logik!
````
