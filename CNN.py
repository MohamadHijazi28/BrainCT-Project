import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import time
from keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from keras.callbacks import ModelCheckpoint, EarlyStopping
from Extraction import load_and_extract_hog_features

device = torch.device('cuda' if torch.cuda.is_available else 'cpu')
print('device: ', device)

dataset_names = [
    "Epidural",
    "Fracture_Yes_No",
    "Intraparenchymal",
    "Intraventricular",
    "No_Hemorrhage",
    "Subarachnoid",
    "Subdural"
]

for name in dataset_names:

    print(f"\nTRAINING ON DATASET: {name}")

    # Directory to save graphs for each dataset
    graphs_dir = f"results/graphs/CNN/{name}"
    os.makedirs(graphs_dir, exist_ok=True)

    # Model checkpoint
    model_checkpoint = ModelCheckpoint(
        os.path.join(graphs_dir, "best_model.h5"),
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        save_weights_only=False,
        verbose=1,
    )

    # Early stopping
    early_stopping = EarlyStopping(
        monitor="val_loss",
        mode="min",
        patience=5,
        verbose=1,
        restore_best_weights=True,
    )

    # Dataset paths
    base_dir = "CTBrain/merged_images/augminted/doubled/"
    current_dir = os.path.join(base_dir, name)

    Features_path = f"{name}_features.npy"
    Labels_path = f"{name}_labels.npy"
    matrix_filename = f"results/{name}_CNN.png"
    model_name = f"models/{name}_CNN.h5"

    # Start timer
    start_time = time.time()

    # Cache directory
    cache_dir = "cache"
    os.makedirs(cache_dir, exist_ok=True)

    #LOAD OR EXTRACT FEATURES
    if not os.path.exists(os.path.join(cache_dir, Features_path)):
        print(f"Extracting HOG features for {name}...")
        features, labels = load_and_extract_hog_features(current_dir)
        np.save(os.path.join(cache_dir, Features_path), features)
        np.save(os.path.join(cache_dir, Labels_path), labels)
    else:
        print(f"Loading cached features for {name}")
        features = np.load(os.path.join(cache_dir, Features_path))
        labels = np.load(os.path.join(cache_dir, Labels_path))

    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42
    )

    # Reshape input for CNN
    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

    model = Sequential([
        Conv1D(100, kernel_size=3, activation='relu', input_shape=(X_train.shape[1], 1)),
        MaxPooling1D(pool_size=2),
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    # TRAIN CNN
    history = model.fit(
        X_train, y_train,
        epochs=15,
        batch_size=16,
        validation_split=0.2,
        verbose=1,
        callbacks=[model_checkpoint, early_stopping]
    )

    # EVALUATE
    y_pred = (model.predict(X_test) > 0.5).astype(int)
    accuracy = accuracy_score(y_test, y_pred)
    print(f'\nAccuracy ({name}): {accuracy}\n')

    model.save(model_name)
    print(f"Model saved at: {model_name}")

    # Loss graph
    plt.figure(figsize=(12, 6))
    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title(f"{name} - Loss vs Epochs")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig(os.path.join(graphs_dir, name + "_loss_graph.png"))
    plt.close()

    # Accuracy graph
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

    print(f"Training time for {name}: {time.time() - start_time:.2f} seconds")