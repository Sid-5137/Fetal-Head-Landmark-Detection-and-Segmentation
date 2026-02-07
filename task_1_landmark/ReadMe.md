# Fetal Head Landmark Detection Challenge

## 1. Project Overview
This project implements a deep learning solution for automated fetal head landmark detection from ultrasound images. The solution evolved through three hypotheses:
1.  **Hypothesis 1 (Baseline):** Direct Coordinate Regression (ResNet18).
2.  **Hypothesis 2 (Spatial):** Heatmap Regression (U-Net).
3.  **Hypothesis 3 (Final):** Attentive Feature Pyramid Network (AFPF).

## 2. Folder Structure Description
* **`task_1_landmark/Model Weights/`**: Contains the trained weights for all three models.
    * `hypothesis_1_model.pth`: Baseline ResNet weights.
    * `hypothesis_2_model.pth`: U-Net weights.
    * `hypothesis_3_model.pth`: **Best performing model (H3)**.
* **`task_1_landmark/Python Script/`**:
    * `Tester.py`: A modular CLI tool for testing models on new images.
    * `Assets/models.py`: Shared model architecture definitions.
    * `Trainer.ipynb`: The Jupyter notebook used for training and ablation studies.
* **`task_1_landmark/Report/`**: Contains the technical report PDF.

## 3. How to Run the Tester
A `Tester.py` script is provided to evaluate the models on any input ultrasound image. It requires the `Assets` folder to be present.

**Requirements:**
* Python 3.8+
* Libraries: `torch`, `torchvision`, `opencv-python`, `matplotlib`, `numpy`, `scikit-learn`, `pandas`

**Command Line Usage:**
Open a terminal in the project root and run:

```bash
python "task_1_landmark/Python Script/Tester.py" --image "path/to/your/test_image.png"