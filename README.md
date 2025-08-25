# Simple Anomaly Detection (IoT) — Minimal Project

This minimal project trains an IsolationForest on synthetic sensor data (temperature, humidity, sound_volume) and exposes a simple Flask REST API to return anomaly scores.

Quick start (Windows PowerShell):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train.py
python api.py
# in another terminal, simulate stream
python simulate_stream.py
```

Endpoints:
- POST /predict with JSON single object or list. Required fields: temperature, humidity, sound_volume.

Example:

```json
{
  "temperature": 72.1,
  "humidity": 38.2,
  "sound_volume": 59.4
}
```

Next steps: run `pytest` to execute the basic tests.
