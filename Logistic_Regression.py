import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
import time
from Extraction import load_and_extract_hog_features
import joblib

# List of datasets
dataset_names = [
    "Epidural",
    "Fracture_Yes_No",
    "Intraparenchymal",
    "Intraventricular",
    "No_Hemorrhage",
    "Subarachnoid",
    "Subdural"
]

# Base directory for images
base_dir = "CTBrain/merged_images/augminted/doubled/"

# Cache directory
cache_dir = "cache"
os.makedirs(cache_dir, exist_ok=True)

for name in dataset_names:

    print(f"TRAINING Logistic Regression ON DATASET: {name}")

    start_time = time.time()

    # Paths
    data_dir = os.path.join(base_dir, name)
    features_path = f"{name}_features.npy"
    labels_path = f"{name}_labels.npy"
    model_filename = f"models/{name}_LR.pkl"
    matrix_filename = f"results/{name}_LR.png"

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

    # TRAIN Logistic Regression
    print("Training Logistic Regression...")
    logistic_regression = LogisticRegression(max_iter=1000)
    logistic_regression.fit(X_train, y_train)
    print("Training completed!")

    # Save model
    joblib.dump(logistic_regression, model_filename)
    print(f"Logistic Regression model saved at: {model_filename}")

    # Predictions
    y_pred = logistic_regression.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy ({name}): {accuracy}")

    # Confusion matrix
    conf_matrix = confusion_matrix(y_test, y_pred)
    plt.figure()
    sns.heatmap(conf_matrix, annot=True, cmap='Blues', fmt='g')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'{name} - Confusion Matrix')
    plt.savefig(matrix_filename)
    plt.close()

    # Execution time
    print(f"Execution time for {name}: {time.time() - start_time:.2f} seconds")
