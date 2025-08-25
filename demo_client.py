import requests
import random
import time

URL = "http://127.0.0.1:5000/predict"

for i in range(10):
    if random.random() < 0.2:
        rec = {
            "temperature": round(random.gauss(85, 2.5), 2),
            "humidity": round(random.gauss(20, 3), 2),
            "sound_volume": round(random.gauss(90, 6), 2),
        }
    else:
        rec = {
            "temperature": round(random.gauss(70, 3), 2),
            "humidity": round(random.gauss(40, 5), 2),
            "sound_volume": round(random.gauss(60, 4), 2),
        }
    try:
        r = requests.post(URL, json=rec, timeout=2)
        print(rec, "->", r.json())
    except Exception as e:
        print("Request failed:", e)
    time.sleep(0.3)
