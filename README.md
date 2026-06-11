# AI-Powered Personalized Energy Optimization Assistant

An SDG 7 aligned Flask project that helps households, offices, and educational institutions reduce electricity usage, energy cost, and carbon emissions.

## Features

- Cleans and preprocesses hourly energy data.
- Generates time features such as hour, day, month, weekday, weekend, lag values, and rolling averages.
- Trains a Random Forest regression model to forecast electricity consumption.
- Uses Isolation Forest to detect unusual or wasteful energy events.
- Produces personalized energy-saving recommendations.
- Estimates monthly bill reduction and CO2 reduction.
- Includes an interactive dashboard with usage, forecast, appliance load, anomaly alerts, and savings simulation.
- Supports CSV upload and retrains the models on the uploaded dataset.

## Tech Stack

- Python
- Flask
- Pandas
- NumPy
- Scikit-learn
- Chart.js
- HTML, CSS, JavaScript

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

## Deploy

This project is ready for cloud deployment with Gunicorn.

### Render

1. Push this folder to a GitHub repository.
2. Create a new Render Web Service.
3. Connect the GitHub repository.
4. Use these settings:

| Setting | Value |
| --- | --- |
| Environment | Python |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `gunicorn app:app` |

The included `render.yaml`, `Procfile`, and `runtime.txt` files already contain these settings.

### Railway or Heroku-style hosts

Use the included `Procfile`:

```bash
web: gunicorn app:app
```

Make sure the platform installs dependencies from `requirements.txt`.

## Dataset Format

The project creates `data/energy_consumption_sample.csv` automatically on first run. You can also regenerate it manually:

```bash
python preprocess.py
```

For uploaded CSV files, these columns are supported:

| Column | Required | Description |
| --- | --- | --- |
| `timestamp` | Yes | Date and time of the reading |
| `total_kwh` | Yes | Total electricity consumption |
| `temperature_c` | No | Temperature in Celsius |
| `humidity_pct` | No | Humidity percentage |
| `occupancy` | No | Number of people present |
| `ac_kwh` | No | AC energy consumption |
| `lighting_kwh` | No | Lighting energy consumption |
| `appliances_kwh` | No | Appliance energy consumption |
| `computers_kwh` | No | Computer or lab device energy consumption |

## Project Modules

- `app.py`: Flask backend, model training, APIs, anomaly detection, forecasting, recommendations.
- `preprocess.py`: Sample dataset generation script.
- `templates/index.html`: Interactive dashboard UI.
- `requirements.txt`: Python dependencies.

## API Endpoints

- `GET /`: Dashboard page.
- `GET /api/dashboard`: Returns summary metrics, chart series, forecast, anomaly alerts, and recommendations.
- `POST /api/simulate`: Calculates savings from optimization percentages.
- `POST /upload`: Uploads a CSV dataset and retrains the models.

## SDG 7 Impact

The assistant supports affordable and clean energy by forecasting demand, detecting wastage, reducing avoidable consumption, lowering electricity costs, and making users aware of the carbon footprint linked to their energy behavior.
