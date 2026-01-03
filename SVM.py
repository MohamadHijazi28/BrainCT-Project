import os
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import time
import torch
from Extraction import load_and_extract_hog_features

device = torch.device('cuda' if torch.cuda.is_available else 'cpu')
print('device:', device)

# LIST OF DATASETS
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
base_dir = (
    "CTBrain/merged_images/augminted/doubled/"
)

# Cache directory
cache_dir = "cache"
os.makedirs(cache_dir, exist_ok=True)

for name in dataset_names:

    print(f"TRAINING SVM ON DATASET: {name}")

    start_time = time.time()

    # Paths
    data_dir = os.path.join(base_dir, name)
    features_path = f"{name}_features.npy"
    labels_path = f"{name}_labels.npy"
    model_filename = f"models/{name}_SVM.h5"
    matrix_filename = f"results/{name}_SVM.png"

    # LOAD OR EXTRACT FEATURES
    if not os.path.exists(os.path.join(cache_dir, features_path)):
        print(f"Extracting HOG features for {name}...")
        features, labels = load_and_extract_hog_features(data_dir)
        np.save(os.path.join(cache_dir, features_path), features)
        np.save(os.path.join(cache_dir, labels_path), labels)
    else:
        print(f"Loading cached features for {name}")
        features = np.load(os.path.join(cache_dir, features_path))
        labels = np.load(os.path.join(cache_dir, labels_path))

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42
    )

    # TRAIN SVM
    print("Training SVM...")
    svm_model = SVC()
    svm_model.fit(X_train, y_train)
    print("Training completed!")

    # Predictions
    y_pred = svm_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy ({name}): {accuracy}")

    # SAVE MODEL
    joblib.dump(svm_model, model_filename)
    print(f"SVM model saved at: {model_filename}")

    # CONFUSION MATRIX
    conf_matrix = confusion_matrix(y_test, y_pred)
    plt.figure()
    sns.heatmap(conf_matrix, annot=True, cmap='Blues', fmt='g')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'SVM Confusion Matrix - {name}')
    plt.savefig(matrix_filename)
    plt.close()

    print(f"Execution time for {name}: {time.time() - start_time:.2f} seconds")
