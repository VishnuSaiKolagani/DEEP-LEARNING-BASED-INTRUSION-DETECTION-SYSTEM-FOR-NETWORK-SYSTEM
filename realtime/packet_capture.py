import pandas as pd
import time
import random

print("Starting IDS packet simulation using NSL-KDD dataset...")

# Load NSL-KDD dataset
data = pd.read_csv("dataset/KDDTrain+.txt", header=None)

# Select only required columns (simulate packet features)
# Packet Length | Protocol | Time Interval
while True:
    row = data.sample(1).iloc[0]

    packet_length = random.randint(60, 1500)   # realistic packet size
    protocol = random.choice([6, 17])           # TCP=6, UDP=17
    interval = round(random.uniform(0.001, 0.05), 4)

    packet = [packet_length, protocol, interval]

    print("Simulated packet:", packet)

    time.sleep(1)
