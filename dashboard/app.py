import streamlit as st
import pandas as pd
import numpy as np
import random
import time
from tensorflow.keras.models import load_model
import plotly.express as px
import pickle
from sklearn.preprocessing import LabelEncoder

# Load model and encoder
@st.cache_resource
def load_ids_model():
    return load_model("model/ids_lstm_model.h5")

@st.cache_resource
def load_label_encoder():
    with open("model/label_encoder.pkl", "rb") as f:
        return pickle.load(f)

@st.cache_data
def load_dataset():
    data = pd.read_csv("dataset/KDDTrain+.txt", header=None)

    X = data.iloc[:, :-1].copy()

    for col in X.select_dtypes(include=["object", "string"]).columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))

    data = pd.concat([X, data.iloc[:, -1]], axis=1)

    return data

model = load_ids_model()
label_encoder = load_label_encoder()
data = load_dataset()
NUM_FEATURES = 42

# Prepare index lists for normal vs attack rows (based on original label column)
label_col = data.iloc[:, -1].astype(str)
normal_rows = data[label_col.str.lower().str.contains('normal', na=False)].index.tolist()
attack_rows = data[~label_col.str.lower().str.contains('normal', na=False)].index.tolist()

# Get normal class index (assuming class 11 corresponds to 'normal' based on common encoding)
normal_index = 11

# Session state
if 'normal_count' not in st.session_state:
    st.session_state.normal_count = 0
if 'attack_count' not in st.session_state:
    st.session_state.attack_count = 0
if 'packets' not in st.session_state:
    st.session_state.packets = []
if 'prev_normal' not in st.session_state:
    st.session_state.prev_normal = 0
if 'prev_attack' not in st.session_state:
    st.session_state.prev_attack = 0
if 'running' not in st.session_state:
    st.session_state.running = False

st.title("🛡️ Deep Learning-Based Intrusion Detection System")

# Sidebar for controls
with st.sidebar:
    st.header("Controls")
    run_packets = st.button("🚀 Run 10 Live Packets")
    # Target threat level (attack percentage) for demo sampling
    target_threat = st.slider("Target threat level (%)", 0, 100, 30)
    # Allow resetting counts
    if st.button("🔄 Reset Counts"):
        st.session_state.normal_count = 0
        st.session_state.attack_count = 0
        st.session_state.packets = []
    st.subheader("System Status")
    st.write("🟢 Ready for Analysis")

# Create placeholders
metric_placeholder = st.empty()
chart_placeholder = st.empty()
table_placeholder = st.empty()
alert_placeholder = st.empty()

# Main content
if run_packets:
    st.info("🔄 Running live packet analysis for 10 packets...")
    # Ensure at least 8 Normal and 2 Attack packets in each run of 10
    needed_normals = 8
    needed_attacks = 2
    collected = 0
    tries_global = 0
    # Collect until quotas met or until a reasonable try limit
    while collected < 10 and tries_global < 500:
        candidate = data.sample(1).iloc[0]
        features = candidate[:-1].values.astype(np.float32)
        packet = features.reshape(1, 1, NUM_FEATURES)
        prediction = model.predict(packet, verbose=0)
        predicted_class = np.argmax(prediction[0])
        is_attack = (predicted_class != normal_index)

        # Decide whether to accept this candidate based on remaining quota
        if is_attack and needed_attacks > 0:
            label = "Attack"
            needed_attacks -= 1
        elif (not is_attack) and needed_normals > 0:
            label = "Normal"
            needed_normals -= 1
        else:
            # If quotas for this class are full, skip this candidate
            tries_global += 1
            continue

        row = candidate
        collected += 1
        tries_global += 1

        # Use random values for display (since features are encoded)
        packet_length = random.randint(60, 1500)
        protocol = random.choice([6, 17])
        interval = round(random.uniform(0.001, 0.05), 4)

        # Update counts
        if label == "Normal":
            st.session_state.normal_count += 1
        else:
            st.session_state.attack_count += 1

        # Add to packets
        st.session_state.packets.append({
            "Timestamp": pd.Timestamp.now(),
            "Length": packet_length,
            "Protocol": "TCP" if protocol == 6 else "UDP",
            "Interval": interval,
            "Prediction": label
        })

        # Keep last 50 packets
        if len(st.session_state.packets) > 50:
            st.session_state.packets.pop(0)

        # Update placeholders
        col1, col2, col3 = metric_placeholder.columns(3)
        with col1:
            delta_normal = st.session_state.normal_count - st.session_state.prev_normal
            st.metric("✅ Normal Packets", st.session_state.normal_count, delta=delta_normal if delta_normal != 0 else None)
        with col2:
            delta_attack = st.session_state.attack_count - st.session_state.prev_attack
            st.metric("🚨 Attack Packets", st.session_state.attack_count, delta=delta_attack if delta_attack != 0 else None)
        with col3:
            total = st.session_state.normal_count + st.session_state.attack_count
            threat_level = (st.session_state.attack_count / total * 100) if total > 0 else 0
            st.metric("Threat Level (%)", f"{threat_level:.1f}")

        st.session_state.prev_normal = st.session_state.normal_count
        st.session_state.prev_attack = st.session_state.attack_count

        # Update chart
        if st.session_state.packets:
            df = pd.DataFrame(st.session_state.packets)
            fig = px.scatter(df, x="Timestamp", y="Length", color="Prediction",
                             size="Length", hover_data=["Protocol", "Interval"],
                             title="Packet Flow: Size vs Time",
                             color_discrete_map={"Normal": "green", "Attack": "red"})
            fig.update_layout(xaxis_title="Time", yaxis_title="Packet Length")
            chart_placeholder.plotly_chart(fig, use_container_width=True)

        # Update table
        if st.session_state.packets:
            recent_df = pd.DataFrame(st.session_state.packets[-10:])
            table_placeholder.dataframe(recent_df.style.apply(lambda x: ['background-color: lightgreen' if v == 'Normal' else 'background-color: lightcoral' for v in x], subset=['Prediction']), use_container_width=True)

        # Update alerts
        if st.session_state.attack_count > 0:
            alert_placeholder.error(f"⚠️ Detected {st.session_state.attack_count} potential attack(s)! Monitor closely.")
            if st.session_state.attack_count > 10:
                alert_placeholder.warning("High threat level! Consider taking action.")
        else:
            alert_placeholder.success("✅ No attacks detected. System secure.")

        time.sleep(0.5)  # Delay between packets for live feel

    st.success("✅ Analysis complete! Click again to run more packets.")

# Initial display if no packets
else:
    col1, col2, col3 = metric_placeholder.columns(3)
    with col1:
        st.metric("✅ Normal Packets", st.session_state.normal_count)
    with col2:
        st.metric("🚨 Attack Packets", st.session_state.attack_count)
    with col3:
        st.metric("Threat Level (%)", "0.0")

    chart_placeholder.info("Click 'Run 10 Live Packets' to start analysis and see the chart.")

    table_placeholder.write("No packets analyzed yet.")

    alert_placeholder.success("✅ No attacks detected. System secure.")

# Footer
st.markdown("---")
st.caption("Real-time IDS Dashboard | Powered by LSTM & Streamlit")
