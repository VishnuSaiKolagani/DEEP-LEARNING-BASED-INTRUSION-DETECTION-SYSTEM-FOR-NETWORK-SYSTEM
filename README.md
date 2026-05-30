Deep Learning-Based Intrusion Detection System for Network Security

📌 Project Overview

This project implements a Deep Learning-Based Intrusion Detection System (IDS) for network security using an LSTM (Long Short-Term Memory) neural network and the NSL-KDD dataset. The system analyzes network traffic and classifies packets as either Normal or Attack, helping detect potential security threats in real time.

A user-friendly dashboard built with Streamlit provides live packet analysis, threat monitoring, visualizations, and attack alerts.

---

🎯 Objectives

- Detect malicious network activities using deep learning.
- Classify network traffic into Normal and Attack categories.
- Visualize packet flow and threat levels in real time.
- Provide an interactive dashboard for security monitoring.

---

🛠️ Technologies Used

- Python
- TensorFlow / Keras
- LSTM Neural Network
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Plotly
- NSL-KDD Dataset

---
## 📂 Project Structure

```text
dl_idsproject/
│
├── dashboard/
│   └── app.py
│
├── dataset/
│   └── KDDTrain+.txt
│
├── model/
│   ├── ids_lstm_model.h5
│   └── label_encoder.pkl
│
├── realtime/
├── scripts/
├── training/
│
├── requirements.txt
└── README.md
```



---

⚙️ Features

- Real-time packet analysis simulation
- Deep learning-based attack detection
- Threat level monitoring
- Interactive dashboard
- Packet flow visualization
- Attack alerts and notifications
- Historical packet tracking

---

🧠 Model Information

The project uses an LSTM (Long Short-Term Memory) model trained on the NSL-KDD dataset.

Workflow

1. Load network traffic data.
2. Preprocess categorical features using Label Encoding.
3. Train the LSTM model.
4. Save the trained model.
5. Perform real-time packet prediction.
6. Display results on the Streamlit dashboard.

---

📊 Dashboard Metrics

The dashboard displays:

- ✅ Normal Packets Count
- 🚨 Attack Packets Count
- 📈 Threat Level Percentage
- 📦 Packet Length Analysis
- 📉 Packet Flow Visualization
- ⚠️ Security Alerts

---

🚀 Installation

Clone the Repository

git clone https://github.com/VishnuSaiKolagani/DEEP-LEARNING-BASED-INTRUSION-DETECTION-SYSTEM-FOR-NETWORK-SYSTEM.git

Navigate to Project Directory

cd DEEP-LEARNING-BASED-INTRUSION-DETECTION-SYSTEM-FOR-NETWORK-SYSTEM

Install Dependencies

pip install -r requirements.txt

---

▶️ Running the Application

Launch the Streamlit dashboard:https://deep-learning-based-intrusion-detection-system-for-network-sys.streamlit.app/

streamlit run dashboard/app.py

Open the URL displayed in the terminal (usually http://localhost:8501).

---

📈 Dataset

Dataset Used: NSL-KDD

The NSL-KDD dataset is an improved version of the KDD Cup 1999 dataset and is widely used for evaluating intrusion detection systems.

---

🔍 Results

- Successfully classifies network traffic as Normal or Attack.
- Provides real-time monitoring through an interactive dashboard.
- Displays packet statistics and threat analysis visually.

---

🌟 Future Enhancements

- Integration with live network traffic capture.
- Support for multiple attack categories.
- Improved model accuracy using advanced deep learning architectures.
- Cloud deployment and monitoring.
- Automated threat response mechanisms.

---

👨‍💻 Author

Vishnu Sai Kolagani

Bachelor of Technology (B.Tech)

Project: Deep Learning-Based Intrusion Detection System for Network Security

---

📜 License

This project is developed for academic and educational purposes.
