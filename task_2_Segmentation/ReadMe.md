# Fetal Head Segmentation & Biometry Challenge

## 1. Project Overview
This project implements a deep learning solution for automated fetal head segmentation and clinical biometry (BPD/OFD measurement) from ultrasound images. The solution evolved through four hypotheses:
1.  **Hypothesis 1 (Baseline):** Simple U-Net trained from scratch.
2.  **Hypothesis 2 (Attention):** Attention U-Net (Experimental).
3.  **Hypothesis 3 (Accuracy):** ResNet34-UNet (Transfer Learning Baseline).
4.  **Hypothesis 4 (Final):** Robust ResNet34-UNet (Fine-Tuned with Elastic Deformations).

## 2. Folder Structure Description
* **`Model Weights/`**: Contains the trained weights for the baseline and best models.
    * `hypothesis_1.pth`: Baseline Simple U-Net weights.
    * `hypothesis_3.pth`: ResNet34-UNet (Clean) weights.
    * `hypothesis_4_finetuned.pth`: **Best performing model (H4 - Robust)**.
* **`Python Script/`**:
    * `tester.py`: A modular CLI tool for testing models and visualizing BPD/OFD.
    * `Assets/models.py`: Shared model architecture definitions.
    * `trainer.ipynb`: The Jupyter notebook used for training, augmentation, and ablation studies.
* **`Report/`**: Contains the technical report and visualization assets.
    * `Report.pdf`: Comprehensive technical report.

## 3. How to Run the Tester
A `tester.py` script is provided to evaluate the models on any input ultrasound image. It requires the `Assets` folder to be present in the same directory.

**Requirements:**
* Python 3.8+
* Libraries: `torch`, `opencv-python`, `matplotlib`, `numpy`, `albumentations`, `segmentation-models-pytorch`

**Command Line Usage:**
Open a terminal in the project root and run:

```bash
python "Python Script/tester.py" --image "path/to/your/test_image.png"