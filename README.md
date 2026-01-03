# BrainCT-Project
This project aims to detect various brain diseases, including Epidural, Subdural, Intraventricular, Intraparenchymal, Subarachnoid, No_Hemorrhage, and Fracture_Yes_No, using medical images. 

----

### Data Augmentation
Data augmentation is a critical step in training machine learning models. In this project, the data augmentation script is used to increase the size and diversity of the dataset. We apply various transformations to the images, such as rotation, zooming, and flipping. This process helps in improving the model's generalization and robustness.

----

### Model Architectures
Several machine learning and deep learning models have been implemented and trained for disease detection:

#### 1) Convolutional Neural Network (CNN)
The Convolutional Neural Network (CNN) is a deep learning architecture specifically designed for image analysis. In this project, the CNN was used to automatically learn hierarchical and spatial features from image-derived representations, enabling accurate classification of brain abnormalities.

#### 2) Long Short-Term Memory (LSTM)
Long Short-Term Memory (LSTM) is a recurrent neural network architecture capable of modeling sequential dependencies. In this work, LSTM was applied to sequential representations of extracted image features, allowing the model to capture relationships within the feature space for disease prediction.

#### 3) Support Vector Machine (SVM)
Support Vector Machine (SVM) is a classical machine learning algorithm widely used for classification problems. In this project, SVM was trained on handcrafted features extracted from medical images to distinguish between healthy and pathological cases.

#### 4) Logistic Regression
Logistic Regression is a traditional binary classification method that provides a simple and interpretable baseline. It was applied to extracted medical image features to predict the presence or absence of specific brain diseases.

----

### Results
| Model / Disease | Epidural | Fracture_Yes_No | Intraparenchymal | Intraventricular | No_Hemorrhage | Subarachnoid | Subdural |
|-----------------|----------|-----------------|------------------|------------------|---------------|--------------|----------|
| SVM             | **0.8212**   | **0.8262**    | **0.8797**           | **0.9616**       | **0.8032**        | **0.9451**   | **0.9396** |
| Logistic Regression | 0.7611 | 0.7577          | 0.8222           | 0.9283           | 0.7145        | 0.9111       | 0.9148   |
| LSTM            | 0.8128   | 0.8007          | 0.8615           | 0.9512           | 0.7694        | 0.9353       | 0.9299   |
| CNN             | 0.7957   | 0.7719          | 0.8318           | 0.9357           | 0.7513        | 0.9077       | 0.8925   |

