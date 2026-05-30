import numpy as np
import time
import random
from tensorflow.keras.models import load_model

print("Loading trained IDS model...")

# Load trained model
model = load_model("model/ids_lstm_model.h5")

print("Model loaded successfully.")
print("Starting real-time intrusion detection...\n")

NUM_FEATURES = 42   # NSL-KDD feature count

while True:
    # Simulated packet features
    packet_length = random.randint(60, 1500)
    protocol = random.choice([6, 17])  # TCP / UDP
    interval = round(random.uniform(0.001, 0.05), 4)

    # Create full feature vector (42 features)
    features = np.zeros(NUM_FEATURES, dtype=np.float32)

    # Map simulated features (example mapping)
    features[0] = packet_length
    features[1] = protocol
    features[2] = interval

    # Reshape for LSTM → (samples, timesteps, features)
    packet = features.reshape(1, 1, NUM_FEATURES)

    prediction = model.predict(packet, verbose=0)

    label = "ATTACK" if prediction[0][0] > 0.5 else "NORMAL"

    print(f"Packet: len={packet_length}, proto={protocol}, int={interval} → {label}")

    time.sleep(1)