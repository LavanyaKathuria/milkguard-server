"""
Food Spoilage Detection — MQTT Prediction Server
=================================================
Runs on your LAPTOP. Receives sensor data from ESP8266,
predicts spoilage class, publishes result back.

Usage: python prediction_server.py
Requires: rf_model.pkl  scaler.pkl  label_encoder.pkl  in same folder
"""
import paho.mqtt.client as mqtt
import json, joblib, numpy as np, warnings
warnings.filterwarnings("ignore")

BROKER    = "broker.hivemq.com"
PORT      = 1883
SUB_TOPIC = "food/sensor/data"
PUB_TOPIC = "food/ml/prediction"

rf     = joblib.load("rf_model.pkl")
scaler = joblib.load("scaler.pkl")
le     = joblib.load("label_encoder.pkl")

print("="*55)
print("  Food Spoilage ML Prediction Server")
print("="*55)
print(f"\nScaler ranges:  gas {scaler.data_min_[0]:.0f}–{scaler.data_max_[0]:.0f}"
      f"  hum {scaler.data_min_[1]:.0f}–{scaler.data_max_[1]:.0f}%"
      f"  temp {scaler.data_min_[2]:.0f}–{scaler.data_max_[2]:.0f}°C")
print(f"Classes: {list(le.classes_)}")
print(f"\nConnecting to {BROKER}:{PORT} ...")

def on_connect(c, u, f, rc, properties=None):    
    if rc == 0:
        c.subscribe(SUB_TOPIC)
        print("Connected. Listening for sensor data...\n")
    else:
        print(f"Connection failed rc={rc}")

def on_message(c, u, msg):
    try:
        d    = json.loads(msg.payload.decode())
        raw  = np.array([[float(d["gas"]), float(d["hum"]), float(d["temp"])]])
        norm = scaler.transform(raw)
        pred = le.inverse_transform(rf.predict(norm))[0]
        conf = float(max(rf.predict_proba(norm)[0]))
        c.publish(PUB_TOPIC, f"{pred}|{conf:.2f}")
        g,h,t = norm[0]
        print(f"[IN]  gas={d['gas']:.0f}({g:.3f})  hum={d['hum']:.1f}({h:.3f})"
              f"  temp={d['temp']:.1f}({t:.3f})")
        print(f"[OUT] {pred}  ({conf*100:.0f}% confidence)\n")
    except Exception as e:
        print(f"Error: {e}")

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="food_server")
client.on_connect = on_connect
client.on_message = on_message
client.connect(BROKER, PORT, keepalive=60)
client.loop_forever()
