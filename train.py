"""Train a simple IsolationForest on synthetic sensor data and save the model.
Produces model.joblib in the project root.
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(PROJECT_ROOT, "model.joblib")


def generate_synthetic_data(n_normal=1000, n_anom=50, random_state=42):
    rng = np.random.RandomState(random_state)
    # Normal data: temperature ~ N(70,3), humidity ~ N(40,5), sound ~ N(60,4)
    temp_norm = rng.normal(loc=70, scale=3, size=n_normal)
    hum_norm = rng.normal(loc=40, scale=5, size=n_normal)
    sound_norm = rng.normal(loc=60, scale=4, size=n_normal)

    # Anomalies: shifted values
    temp_anom = rng.normal(loc=85, scale=2.5, size=n_anom)
    hum_anom = rng.normal(loc=20, scale=3, size=n_anom)
    sound_anom = rng.normal(loc=90, scale=6, size=n_anom)

    X_norm = np.vstack([temp_norm, hum_norm, sound_norm]).T
    X_anom = np.vstack([temp_anom, hum_anom, sound_anom]).T

    X = np.vstack([X_norm, X_anom])
    y = np.hstack([np.zeros(n_normal, dtype=int), np.ones(n_anom, dtype=int)])

    df = pd.DataFrame(X, columns=["temperature", "humidity", "sound_volume"])
    df["label"] = y
    return df


def train_and_save(model_path=MODEL_PATH, contamination=0.05, random_state=42):
    df = generate_synthetic_data(n_normal=1000, n_anom=50, random_state=random_state)
    X = df[["temperature", "humidity", "sound_volume"]].values
    y = df["label"].values

    clf = IsolationForest(contamination=contamination, random_state=random_state)
    clf.fit(X)

    # Use decision_function: higher means more normal.
    scores_raw = clf.decision_function(X)
    # compute calibration values from training data so we can scale single records later
    raw_max = float(scores_raw.max())
    raw_min = float(scores_raw.min())

    # invert and scale to 0..1 for evaluation
    if raw_max == raw_min:
        scores = np.ones_like(scores_raw) * 0.5
    else:
        scores = (raw_max - scores_raw) / (raw_max - raw_min)

    auc = roc_auc_score(y, scores)
    print(f"Trained IsolationForest; ROC AUC on synthetic data: {auc:.3f}")

    # save model together with calibration min/max so API can scale single records
    payload = {"model": clf, "raw_min": raw_min, "raw_max": raw_max}
    joblib.dump(payload, model_path)
    print(f"Saved model+calibration to {model_path}")
    return model_path


if __name__ == "__main__":
    train_and_save()
