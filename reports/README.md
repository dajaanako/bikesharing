# Vorhersage der Fahrradverleih-Nachfrage

Ein Data-Science-Projekt zur Vorhersage der Nachfrage nach Fahrradverleih mithilfe von maschinellem Lernen. Das Projekt umfasst explorative Datenanalyse, Feature-Engineering, Modellentwicklung und eine interaktive Gradio-Webanwendung für Echtzeitvorhersagen.

## Projektüberblick

Dieses Projekt analysiert Daten zum Fahrradverleih in Washington D.C. und erstellt ein lineares Regressionsmodell zur Vorhersage der stündlichen Fahrradverleih-Nachfrage. Das Modell berücksichtigt verschiedene Faktoren wie:
- **Wetterbedingungen** (Temperatur, Luftfeuchtigkeit, Windgeschwindigkeit, Wettertyp)
- **Zeitliche Merkmale** (Tageszeit, Monatstag)
- **Besondere Tage** (Feiertage, Arbeitstage)

## Wichtigste Ergebnisse

| Metrik | Training | Test |
|--------|----------|------|
| **R² Score** | 0.629 | 0.622 |
| **MAE** | ~59 Fahrräder | ~78 Fahrräder |
| **RMSE** | ~109 Fahrräder | ~142 Fahrräder |

Das Modell erklärt ungefähr **62% der Varianz** bei der Fahrradverleih-Nachfrage und ist somit ein zuverlässiges Vorhersage-Werkzeug.

## Schnellstart

### Voraussetzungen

Dieses Projekt verwendet [uv](https://github.com/astral-sh/uv) für die Abhängigkeitsverwaltung. Installieren Sie es gemäß dieser Anleitung: [https://github.com/kirenz/uv-setup](https://github.com/kirenz/uv-setup)

### Installation

```bash
# Repository klonen
git clone <repository-url>
cd final_project

# Abhängigkeiten installieren
uv sync
```

### Web-Apps ausführen

Das Projekt bietet **drei verschiedene Web-Interfaces** für Vorhersagen. Wechseln Sie ins `apps`-Verzeichnis und wählen Sie eine:

#### 1. Flask Web App (modernes Dashboard)
```bash
cd apps
python app.py
```
Öffnen Sie dann `http://localhost:5000` im Browser.
- Modernes, responsives HTML/CSS/JavaScript Interface
- RESTful API Backend
- Ideal für Production und Browsing

#### 2. Gradio Bikesharing App (interaktive Vorhersage)
```bash
cd apps
python gradio_bikesharing_app.py
```
Die App startet einen lokalen Server (normalerweise unter `http://127.0.0.1:7860`).
- Einfache, intuitive Bedienung mit Schiebereglern
- Echtzeit-Visualisierungen mit Plotly
- Perfekt zum Erforschen und Testen

#### 3. Gradio Personalbedarfsprognose (mit OpenWeatherMap API)
```bash
cd apps
python gradio_personalbedarfsprognose.py
```
Server läuft auf `http://localhost:8000` (FastAPI + Gradio).
- Kombiniert Echtzeit-Wetterdaten mit Modellvorhersagen
- Berechnet Personalbedarf basierend auf Wettervorhersage
- Weitere Dokumentation in `apps/FLASK_README.md`

**Alle Apps:**
- Ermöglichen Echtzeitvorhersagen durch Parameter-Anpassung
- Zeigen 24-Stunden-Vorhersagen und Visualisierungen
- Nutzen das gleiche trainierte Modell

## Projektstruktur

```
├── README.md                          <- Diese Datei
├── data/
│   ├── raw/                           <- Original Fahrradverleih-Datensätze
│   │   ├── day.csv                    <- Täglich aggregierte Daten
│   │   └── hour.csv                   <- Stündliche Daten (für Modellierung verwendet)
│   ├── interim/                       <- Zwischenprozessierte Daten
│   └── processed/                     <- Finale bereitete Datensätze für Modellierung
│
├── models/
│   └── bikesharing_model_opt.pkl      <- Trainiertes lineares Regressionsmodell
│
├── apps/
│   ├── app.py                          <- Flask Web App Server
│   ├── gradio_bikesharing_app.py       <- Gradio Vorhersage-App
│   ├── gradio_personalbedarfsprognose.py <- Gradio Personal-Prognose-App mit API
│   ├── bikesharing_dashboard.html      <- HTML Dashboard (von Flask serviert)
│   ├── bike_rental_dashboard.html      <- Alt: Statisches Dashboard
│   ├── FLASK_README.md                 <- Dokumentation der Web-Apps
│   └── (weitere Frontend-Assets)
│
├── notebooks/
│   ├── draft-analysis_bikesharing.ipynb  <- Hauptanalyse- und EDA-Notebook
│   ├── feature_importance.csv            <- Feature-Wichtigkeits-Rankings
│   └── day.csv, hour.csv                 <- Datenkopien für Analyse
│
├── reports/
│   ├── report.ipynb                   <- Abschlussbericht mit Ergebnissen
│   ├── slides.md                      <- Präsentationsfolien
│   └── README.md
│
├── references/
│   ├── project-proposal.ipynb          <- Originales Projektvorschlag
│   ├── topic-ideas.ipynb               <- Brainstorming-Dokument
│   └── configLocalData.json            <- Konfigurationsdatei
│
├── pyproject.toml                      <- Projekt-Abhängigkeiten (uv)
├── uv.lock                             <- Dependency Lock-Datei
└── reports/
    ├── README.md                       <- Diese Datei
    ├── report.ipynb                    <- Abschlussbericht
    └── slides.md                       <- Präsentationsfolien
```

## Datenbeschreibung

### Datensatz
- **Quelle**: Fahrradverleih-Daten aus Washington D.C.
- **Zeitraum**: 2 Jahre historische Daten
- **Granularität**: Stündliche Beobachtungen (17.379 Einträge)
- **Zielvariable**: Anzahl der Fahrradausleihen (cnt)

### Wichtigste Features

**Wetter-Features:**
- `temp_c`: Temperatur in Celsius
- `hum_percent`: Luftfeuchtigkeits-Prozentsatz
- `windspeed_kmh`: Windgeschwindigkeit in km/h
- `weather_type`: Klar, Bewölkt, Leichter Regen/Schnee oder Starker Regen

**Zeitliche Features:**
- `hr`: Tageszeit (0-23)
- `mnth`: Monat (1-12)
- `season_meteo`: Meteorologische Jahreszeit (Frühling, Sommer, Herbst, Winter)

**Kontextabhängige Features:**
- `workingday`: Binärer Indikator für Arbeitstage (0 = Wochenende/Feiertag, 1 = Arbeitstag)
- `holiday`: Binärer Indikator für Feiertage

## Analyse-Highlights

### Explorative Datenanalyse
- Saisonale Muster bei der Fahrradverleih-Nachfrage
- Starke Korrelation zwischen Temperatur und Ausleihen
- Spitzennachfrage während der Pendler-Stoßzeiten
- Wetter beeinflusst das Ausleihverhalten erheblich

### Feature-Engineering
- One-Hot-Codierung für kategorische Variablen
- Dummy-Variablenerstellung für zeitliche Features
- Meteorologische Jahreszeiten-Definition angepasst an tatsächliche Wettermuster
- Referenzkategorie-Auswahl für korrektes Modell-Verständnis

### Modellentwicklung
- **Algorithmus**: Lineare Regression
- **Train/Test-Aufteilung**: 80/20
- **Verwendete Features**: 42 technische Features
- **Bewertungsmetriken**: R², MAE, RMSE, Mean Squared Percentage Error

## Web-App Features

### Alle Apps (Bikesharing & Personalbedarfsprognose)
- **Echtzeitvorhersagen**: Passen Sie beliebige Parameter an und sehen Sie Vorhersagen sofort aktualisieren
- **24-Stunden-Vorhersage**: Visualisieren Sie Nachfragemuster für gewählte Bedingungen
- **Interaktive Charts**: Plotly-Visualisierungen (Gradio-Apps) oder Chart.js (Flask)

### Spezifische Features

**Bikesharing Gradio-App:**
- Aktuelle Stunde mit Stern-Marker hervorgehoben
- Benutzer-Aufschlüsselung (registrierte vs. gelegentliche Nutzer)
- Feste Y-Achse (0-800) für intuitive visuelle Vergleiche
- Sofortige Updates beim Schieberegler-Bewegung

**Flask Web App:**
- Modernes HTML/CSS Interface mit Responsive Design
- REST API für Programmatische Nutzung
- Statisches HTML-Dashboard als Fallback

**Personalbedarfsprognose App:**
- Integration mit OpenWeatherMap API für Echtzeit-Wetterdaten
- Automatische Berechnung des Personalbedarfs (1 Mitarbeiter pro 25 Kunden)
- 5-Tages-Vorhersage mit Wetterdaten
- FastAPI Backend mit Gradio Frontend

### Eingabe-Parameter (für alle Vorhersage-Apps)
- **Temperatur** (0-41°C)
- **Luftfeuchtigkeit** (0-100%)
- **Windgeschwindigkeit** (0-67 km/h)
- **Wetterbedingung** (Klar, Leicht bewölkt, Leichter Regen/Schnee, Starker Regen)
- **Tageszeit** (0-23 Uhr)
- **Monat** (1-12)
- **Arbeitstag-Status** (Ja/Nein)
- **Feiertag-Status** (Ja/Nein)

**Zusätzliche Parameter (nur Personalbedarfsprognose):**
- **Stadt** (für OpenWeatherMap API-Abfrage)

## Modell-Leistung

Das Modell zeigt gute Leistung mit einem R² von 0.622 auf Testdaten:
- **Stärken**: Gute Erfassung von Gesamttrends und saisonalen Mustern
- **Limitierungen**: MAE von ~78 Fahrrädern zeigt, dass Vorhersagen um diesen Betrag abweichen können
- **Beste Verwendung**: Strategische Planung und Trendanalyse statt exakte Nachfrageprognosen

## Abhängigkeiten

Wichtigste Pakete:
- `pandas` & `numpy`: Datenmanipulation
- `scikit-learn`: Maschinelles Lernen (Lineare Regression)
- `plotly`: Interaktive Visualisierungen
- `gradio`: Weboberfläche für Vorhersagen
- `joblib`: Modell-Serialisierung

Für die vollständige Liste siehe `pyproject.toml`

## Abhängigkeiten verwalten

Um ein neues Paket hinzuzufügen:

```bash
uv add package-name
```

Um ein Paket zu entfernen:

```bash
uv remove package-name
```

## Hinweise

- Modell trainiert auf historischen Daten aus Washington D.C. (kann auf andere Städte nicht verallgemeinert werden)
- Wetter-Einfluss ist erheblich; erwägen Sie Echtzeit-Wetter-Integration für Produktionsnutzung
- Vorhersagen sind Punktschätzungen; Konfidenzintervalle wären für geschäftliche Entscheidungen wertvoll
- Zeitreihen-Muster deuten auf mögliche Verbesserungen mit ARIMA- oder LSTM-Modellen hin

## Beitragen

Dies ist ein Universitätsprojekt. Für Fragen oder Verbesserungen konsultieren Sie bitte das Analyse-Notebook und den Bericht.

## Lizenz

Universitätsprojekt - Nur zur Ausbildung vorgesehen


