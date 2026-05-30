import pandas as pd
import numpy as np
import os

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout
from tensorflow.keras.utils import to_categorical

# ======================
# LOAD DATA
# ======================
print("Loading NSL-KDD dataset...")
# load dataset relative to this script to avoid cwd issues
script_dir = os.path.dirname(__file__)
dataset_path = os.path.join(script_dir, "..", "dataset", "KDDTrain+.txt")
dataset_path = os.path.abspath(dataset_path)
data = pd.read_csv(dataset_path, header=None)

# Last column = label
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# ======================
# ENCODE CATEGORICAL FEATURES (robust)
# ======================
# Some NSL-KDD columns are categorical (protocol, service, flag). Convert
# any non-numeric columns to numeric labels. Convert values to string first
# to avoid mixed-type issues.
for col in X.columns:
    if X[col].dtype == object or X[col].apply(lambda v: isinstance(v, str)).any():
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))

# Ensure all features are numeric; coerce any remaining non-numeric to NaN
X = X.apply(pd.to_numeric, errors="coerce")
# Replace NaNs with 0 (or consider imputing); this prevents scaler errors
X = X.fillna(0)

# Encode labels (y) and convert to categorical
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y.astype(str))
y = to_categorical(y)

# ======================
# SCALE FEATURES
# ======================
scaler = StandardScaler()
X = scaler.fit_transform(X)

# ======================
# RESHAPE FOR LSTM
# ======================
X = X.reshape(X.shape[0], 1, X.shape[1])

# ======================
# TRAIN / TEST SPLIT
# ======================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ======================
# BUILD LSTM MODEL
# ======================
model = Sequential()
model.add(LSTM(128, input_shape=(1, X.shape[2]), return_sequences=True))
model.add(Dropout(0.3))
model.add(LSTM(64))
model.add(Dropout(0.3))
model.add(Dense(y.shape[1], activation="softmax"))

model.compile(
    loss="categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

model.summary()

# ======================
# TRAIN MODEL
# ======================
print("Training IDS model...")
model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=256,
    validation_data=(X_test, y_test)
)

# ======================
# SAVE MODEL (ABSOLUTE PATH)
# ======================
os.makedirs("model", exist_ok=True)
model_path = os.path.join(os.getcwd(), "model", "ids_lstm_model.h5")
model.save(model_path)

# Save label encoder
import pickle
with open(os.path.join(os.getcwd(), "model", "label_encoder.pkl"), "wb") as f:
    pickle.dump(label_encoder, f)

print("MODEL SAVED AT:", model_path)
