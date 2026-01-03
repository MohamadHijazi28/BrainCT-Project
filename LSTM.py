import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from keras.callbacks import ModelCheckpoint, EarlyStopping
import time
from Extraction import load_and_extract_hog_features

# Define datasets
dataset_names = [
    "Epidural",
    "Fracture_Yes_No",
    "Intraparenchymal",
    "Intraventricular",
    "No_Hemorrhage",
    "Subarachnoid",
    "Subdural"
]

# Base directory
base_dir = "CTBrain/merged_images/augminted/doubled/"

# Graphs directory
graphs_base_dir = "results/graphs/LSTM"
os.makedirs(graphs_base_dir, exist_ok=True)

# Cache directory
cache_dir = "cache"
os.makedirs(cache_dir, exist_ok=True)

for name in dataset_names:
    print(f"TRAINING LSTM ON DATASET: {name}")

    start_time = time.time()

    # Paths
    data_dir = os.path.join(base_dir, name)
    features_path = f"{name}_features.npy"
    labels_path = f"{name}_labels.npy"
    model_name = f"models/{name}_LSTM.h5"
    matrix_filename = f"results/{name}_LSTM.png"
    graphs_dir = os.path.join(graphs_base_dir, name)
    os.makedirs(graphs_dir, exist_ok=True)

    # Callbacks
    model_checkpoint = ModelCheckpoint(
        os.path.join(graphs_dir, name + "_best_model.h5"),
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        save_weights_only=False,
        verbose=1,
    )
    early_stopping = EarlyStopping(
        monitor="val_loss",
        mode="min",
        patience=5,
        verbose=1,
        restore_best_weights=True,
    )

    # LOAD OR EXTRACT HOG FEATURES
    if not os.path.exists(os.path.join(cache_dir, features_path)):
        print(f"Extracting HOG features for {name}...")
        features, labels = load_and_extract_hog_features(data_dir)
        np.save(os.path.join(cache_dir, features_path), features)
        np.save(os.path.join(cache_dir, labels_path), labels)
    else:
        print(f"Loading cached features for {name}")
        features = np.load(os.path.join(cache_dir, features_path))
        labels = np.load(os.path.join(cache_dir, labels_path))

    # SPLIT DATASET
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42
    )

    # Reshape for LSTM
    X_train = X_train.reshape(X_train.shape[0], 1, X_train.shape[1])
    X_test = X_test.reshape(X_test.shape[0], 1, X_test.shape[1])

    # DEFINE LSTM MODEL
    model = Sequential()
    model.add(LSTM(64, input_shape=(X_train.shape[1], X_train.shape[2])))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    # TRAIN LSTM
    history = model.fit(
        X_train,
        y_train,
        epochs=15,
        batch_size=32,
        validation_split=0.2,
        verbose=1,
        callbacks=[model_checkpoint, early_stopping]
    )

    # EVALUATE
    y_pred = (model.predict(X_test) > 0.5).astype(int)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy ({name}): {accuracy}")

    model.save(model_name)
    print(f"LSTM model saved at: {model_name}")

    # Loss
    plt.figure(figsize=(12, 6))
    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title(f"{name} - Loss vs Epochs")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig(os.path.join(graphs_dir, name + "_loss_graph.png"))
    plt.close()

    # Accuracy
    plt.figure(figsize=(12, 6))
    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title(f"{name} - Accuracy vs Epochs")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.savefig(os.path.join(graphs_dir, name + "_accuracy_graph.png"))
    plt.close()

    # Confusion matrix
    conf_matrix = confusion_matrix(y_test, y_pred)
    plt.figure()
    sns.heatmap(conf_matrix, annot=True, cmap='Blues', fmt='g')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'{name} - Confusion Matrix')
    plt.savefig(matrix_filename)
    plt.close()

    print(f"Execution time for {name}: {time.time() - start_time:.2f} seconds")
