import os
import numpy as np
import joblib
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from keras.models import load_model

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Categories
dataset_names = [
    "Epidural",
    "Fracture_Yes_No",
    "Intraparenchymal",
    "Intraventricular",
    "No_Hemorrhage",
    "Subarachnoid",
    "Subdural"
]

# Directories
base_dir = "CTBrain/merged_images/augminted/doubled/"
cache_dir = "cache"
models_dir = "models"

for name in dataset_names:
    print(f"Category: {name}")

    # Load cached features
    features = np.load(os.path.join(cache_dir, f"{name}_features.npy"))
    labels = np.load(os.path.join(cache_dir, f"{name}_labels.npy"))

    # Train / Test split (same as training)
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42
    )

    # SVM
    svm_model = joblib.load(os.path.join(models_dir, f"{name}_SVM.h5"))
    y_pred_svm = svm_model.predict(X_test)
    acc_svm = accuracy_score(y_test, y_pred_svm)

    # Logistic Regression
    lr_model = joblib.load(os.path.join(models_dir, f"{name}_LR.pkl"))
    y_pred_lr = lr_model.predict(X_test)
    acc_lr = accuracy_score(y_test, y_pred_lr)

    # LSTM
    lstm_model = load_model(os.path.join(models_dir, f"{name}_LSTM.h5"))
    X_test_lstm = X_test.reshape(X_test.shape[0], 1, X_test.shape[1])
    y_pred_lstm = (lstm_model.predict(X_test_lstm) > 0.5).astype(int)
    acc_lstm = accuracy_score(y_test, y_pred_lstm)

    # CNN
    cnn_model = load_model(os.path.join(models_dir, f"{name}_CNN.h5"))
    X_test_cnn = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)
    y_pred_cnn = (cnn_model.predict(X_test_cnn) > 0.5).astype(int)
    acc_cnn = accuracy_score(y_test, y_pred_cnn)

    # Print results
    print(f"   SVM Accuracy:                {acc_svm:.4f}")
    print(f"   Logistic Regression Accuracy:{acc_lr:.4f}")
    print(f"   LSTM Accuracy:               {acc_lstm:.4f}")
    print(f"   CNN Accuracy:                {acc_cnn:.4f}")


