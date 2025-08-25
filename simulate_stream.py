"""Simulate a stream of sensor data by POSTing to the API endpoint repeatedly."""
import time
import random
import json
import requests

URL = "http://127.0.0.1:5000/predict"


def random_normal():
    return {
        "temperature": round(random.normalvariate(70, 3), 2),
        "humidity": round(random.normalvariate(40, 5), 2),
        "sound_volume": round(random.normalvariate(60, 4), 2),
    }


def random_anomaly():
    return {
        "temperature": round(random.normalvariate(85, 2.5), 2),
        "humidity": round(random.normalvariate(20, 3), 2),
        "sound_volume": round(random.normalvariate(90, 6), 2),
    }


if __name__ == "__main__":
    print("Streaming to", URL)
    while True:
        # mostly normal, occasional anomaly
        if random.random() < 0.05:
            rec = random_anomaly()
        else:
            rec = random_normal()
        try:
            r = requests.post(URL, json=rec, timeout=2)
            print(rec, "->", r.json())
        except Exception as e:
            print("Request failed:", e)
        time.sleep(0.5)
