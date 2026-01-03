import os
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
import shutil

# Paths
currentDir = Path('CTBrain')
datasetDir = str(Path(currentDir, 'Patients_CT'))

# Reading labels
hemorrhage_diagnosis_df = pd.read_csv(Path('CTBrain/hemorrhage_diagnosis.csv'))
hemorrhage_diagnosis_array = hemorrhage_diagnosis_df.values  # Use .values instead of ._get_values
print(hemorrhage_diagnosis_array[0][0])


counter = np.zeros((2, 7))
# 0 - with
# 1 - without

t1 = Path('CTBrain/data_splitted_bone')
t2 = Path('CTBrain/data_splitted_brain')

# Helper function
def safe_copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(src):
        shutil.copy(src, dst)
    else:
        print(f"⚠️ File not found: {src}")

# Iterate over records
for i in tqdm(range(len(hemorrhage_diagnosis_array)), desc="Processing images"):
    patient = int(hemorrhage_diagnosis_array[i][0])
    slice_num = int(hemorrhage_diagnosis_array[i][1])

    patient_str = f"{patient:03d}"  # zero-padded to 3 digits
    bone_path = datasetDir +'/'+ patient_str +'/'+ f"bone/{slice_num}.jpg"
    brain_path = datasetDir +'/'+ patient_str +'/'+ f"brain/{slice_num}.jpg"

    labels = hemorrhage_diagnosis_array[i][2:]  # hemorrhage types + fracture

    categories = [
        "Intraventricular",
        "Intraparenchymal",
        "Subarachnoid",
        "Epidural",
        "Subdural",
        "No_Hemorrhage",
        "Fracture_Yes_No"
    ]

    for j, label in enumerate(labels):
        folder_name = categories[j]
        condition = "with" if label == 1 else "without"

        # Bone
        dst_bone = t1 / folder_name / condition / f"{int(counter[label][j])}.jpg"
        safe_copy(bone_path, dst_bone)

        # Brain
        dst_brain = t2 / folder_name / condition / f"{int(counter[label][j])}.jpg"
        safe_copy(brain_path, dst_brain)

        counter[label][j] += 1
