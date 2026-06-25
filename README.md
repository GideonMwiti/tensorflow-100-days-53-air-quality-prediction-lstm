# Project 53: Air Quality Prediction using LSTM

This project implements a **multivariate LSTM model** in TensorFlow 2 to predict the next-hour **Air Quality Index (AQI)** from historical pollutant sensor readings — PM2.5, NO₂, CO, temperature, and humidity.

---

## Conceptual Overview

### 1. Air Quality Index (AQI)
AQI is a standardised scale used by governments to communicate how polluted the air is. It is computed from the concentration of key pollutants:

| AQI Range | Category | Health Implication |
|-----------|----------|--------------------|
| 0 – 50 | Good | Little or no risk |
| 51 – 100 | Moderate | Acceptable; some sensitive concern |
| 101 – 150 | Unhealthy for Sensitive Groups | Sensitive people at risk |
| 151 – 200 | Unhealthy | Everyone may be affected |
| 201 – 300 | Very Unhealthy | Health alert |
| 301+ | Hazardous | Emergency conditions |

### 2. Synthetic Pollutant Features
Five hourly sensor signals simulating a real urban monitoring station:

| Feature | Typical Range | Pattern |
|---------|--------------|---------|
| `PM2.5` (µg/m³) | 5 – 250 | Rush-hour peaks, seasonal variation |
| `NO2` (µg/m³) | 10 – 200 | Correlated with traffic volume |
| `CO` (mg/m³) | 0.2 – 10 | Daily cycle tied to combustion |
| `Temperature` (°C) | −5 – 40 | Annual + daily sinusoid |
| `Humidity` (%) | 20 – 95 | Inversely correlated with temperature |

**AQI** is derived primarily from PM2.5 with additive contributions from NO₂ and CO, plus noise.

### 3. LSTM Architecture
A single-layer LSTM with Dropout captures temporal dependencies across the 24-hour lookback:

| Layer | Details |
|-------|---------|
| `Input` | Shape `(24, 5)` — 24h lookback × 5 features |
| `LSTM(128)` | `return_sequences=True` — retains sequence information |
| `Dropout(0.2)` | Reduces overfitting |
| `LSTM(64)` | `return_sequences=False` — distills context vector |
| `Dense(32, relu)` | Non-linear projection |
| `Dense(1)` | Predicted next-hour AQI (standardized) |

### 4. AQI Category Classification
After de-standardising predictions back to raw AQI, each prediction is mapped to a health category (Good / Moderate / Unhealthy / etc.) for interpretability.

---

## File Structure

- **[main.py](main.py)**: Full pipeline — data synthesis, preprocessing, LSTM training, evaluation, and 3-panel dashboard.
- **[README.md](README.md)**: This conceptual guide.
- **[.gitignore](.gitignore)**: Excludes Python cache and IDE files.

---

## How to Run

```powershell
pip install tensorflow matplotlib numpy
python main.py
```

---

## Results

Upon execution, the script trains the LSTM model and outputs the following 3-panel dashboard:

![Air Quality Prediction Results](aqi_prediction_results.png)
