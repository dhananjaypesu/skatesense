import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Input, Masking, Bidirectional, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.utils import to_categorical

CSV_FILE = "real_skating_dataset.csv"
MODEL_FILE = "skating_bilstm.keras"
LABEL_FILE = "skating_label_encoder.pkl"
SCALER_FILE = "skating_scaler.pkl"
SEQ_LEN = 30
N_FEATURES = 99
CLASSES = ["Axel","Flip","Lutz","Salchow","Toe Loop"]

def load_dataset():
    df = pd.read_csv(CSV_FILE).sort_values(["sequence_id","frame"])
    cols = [f"lm{i}_{a}" for i in range(33) for a in ["x","y","z"]]
    X, y = [], []
    for sid, group in df.groupby("sequence_id"):
        group = group.sort_values("frame")
        if len(group) != SEQ_LEN: continue
        X.append(group[cols].values.astype(np.float32))
        y.append(group["label"].iloc[0])
    return np.asarray(X), np.asarray(y)

def build_model():
    model = Sequential([
        Input(shape=(SEQ_LEN,N_FEATURES)),
        Masking(mask_value=0.0),
        Bidirectional(LSTM(128, return_sequences=True)),
        Dropout(0.30),
        Bidirectional(LSTM(64)),
        Dropout(0.30),
        Dense(64, activation="relu"),
        Dropout(0.20),
        Dense(len(CLASSES), activation="softmax")
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(0.001),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    return model

def train():
    X, y = load_dataset()
    if len(X) < 10: raise ValueError("Not enough sequences.")
    enc = LabelEncoder(); enc.fit(CLASSES)
    yi = enc.transform(y)
    yc = to_categorical(yi, len(CLASSES))
    Xtr, Xte, ytr, yte = train_test_split(X,yc,test_size=.20,random_state=42,stratify=yi)
    mean = Xtr.mean(axis=(0,1),keepdims=True)
    std = Xtr.std(axis=(0,1),keepdims=True)+1e-7
    Xtr, Xte = (Xtr-mean)/std, (Xte-mean)/std
    joblib.dump({"mean":mean,"std":std}, SCALER_FILE)
    joblib.dump(enc, LABEL_FILE)
    model = build_model()
    callbacks = [
        EarlyStopping(monitor="val_accuracy",patience=12,restore_best_weights=True),
        ModelCheckpoint(MODEL_FILE,monitor="val_accuracy",save_best_only=True)
    ]
    history = model.fit(Xtr,ytr,validation_split=.20,epochs=80,batch_size=32,
                        callbacks=callbacks,verbose=1)
    model = load_model(MODEL_FILE)
    probs = model.predict(Xte,verbose=0)
    pred, actual = np.argmax(probs,1), np.argmax(yte,1)
    print(f"\nTEST ACCURACY: {accuracy_score(actual,pred)*100:.2f}%\n")
    print(classification_report(actual,pred,target_names=enc.classes_,digits=4))

    plt.figure(figsize=(8,5))
    plt.plot(history.history["accuracy"],label="Training Accuracy")
    plt.plot(history.history["val_accuracy"],label="Validation Accuracy")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.title("BiLSTM Accuracy")
    plt.legend(); plt.grid(True); plt.tight_layout(); plt.savefig("accuracy_graph.png",dpi=200); plt.show()

    plt.figure(figsize=(8,5))
    plt.plot(history.history["loss"],label="Training Loss")
    plt.plot(history.history["val_loss"],label="Validation Loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("BiLSTM Loss")
    plt.legend(); plt.grid(True); plt.tight_layout(); plt.savefig("loss_graph.png",dpi=200); plt.show()

    cm = confusion_matrix(actual,pred)
    plt.figure(figsize=(7,6))
    sns.heatmap(cm,annot=True,fmt="d",xticklabels=enc.classes_,yticklabels=enc.classes_)
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion Matrix")
    plt.tight_layout(); plt.savefig("confusion_matrix.png",dpi=200); plt.show()

if __name__ == "__main__":
    train()
