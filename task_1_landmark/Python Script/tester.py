import torch
import numpy as np
import matplotlib.pyplot as plt
import cv2
import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    from Assets.models import get_h1_model, SimpleUNet, AttentiveFPNet
except ImportError:
    print("Error: Could not import 'models.py' from 'Assets/'. check your folder structure.")
    sys.exit(1)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
IMG_SIZE_MODEL = 256
H1_INPUT_SIZE = 224

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.abspath(os.path.join(BASE_DIR, '..', 'Model Weights'))

H1_PATH = os.path.join(WEIGHTS_DIR, "hypothesis_1_model.pth")
H2_PATH = os.path.join(WEIGHTS_DIR, "hypothesis_2_model.pth")
H3_PATH = os.path.join(WEIGHTS_DIR, "hypothesis_3_model.pth")

def load_models():
    print(f"Looking for weights in: {WEIGHTS_DIR}")
    
    h1 = get_h1_model().to(DEVICE)
    h2 = SimpleUNet().to(DEVICE)
    h3 = AttentiveFPNet().to(DEVICE)

    def safe_load(model, path, name):
        if os.path.exists(path):
            try:
                model.load_state_dict(torch.load(path, map_location=DEVICE))
                print(f"✅ {name} Loaded Successfully")
            except Exception as e:
                print(f"❌ {name} Error: {e}")
        else:
            print(f"⚠️ {name} Weights NOT FOUND at: {path}")

    safe_load(h1, H1_PATH, "Hypothesis 1 (ResNet)")
    safe_load(h2, H2_PATH, "Hypothesis 2 (U-Net)")
    safe_load(h3, H3_PATH, "Hypothesis 3 (Attention)")
    
    h1.eval(); h2.eval(); h3.eval()
    return h1, h2, h3

def preprocess_image(img_path):
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Image not found at {img_path}")
    
    # Load Image
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        raise ValueError("Failed to load image. Check format.")
        
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h_orig, w_orig, _ = img_rgb.shape
    
    img_h1 = cv2.resize(img_rgb, (H1_INPUT_SIZE, H1_INPUT_SIZE))
    img_h1 = img_h1 / 255.0
    t_h1 = torch.tensor(img_h1, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    
    img_hm = cv2.resize(img_rgb, (IMG_SIZE_MODEL, IMG_SIZE_MODEL))
    img_hm = img_hm / 255.0
    t_hm = torch.tensor(img_hm, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    
    return img_rgb, t_h1, t_hm, (w_orig, h_orig)

def get_coords(heatmap):
    idx = np.unravel_index(np.argmax(heatmap), heatmap.shape)
    return idx[1], idx[0]

def test_image(img_path, h1, h2, h3):
    img_orig, t_h1, t_hm, (w_orig, h_orig) = preprocess_image(img_path)
    
    print(f"Processing image: {os.path.basename(img_path)} ({w_orig}x{h_orig})")
    
    with torch.no_grad():
        p1 = torch.sigmoid(h1(t_h1)).cpu().numpy()[0]
        p2 = h2(t_hm).cpu().numpy()[0]
        p3 = torch.sigmoid(h3(t_hm)).cpu().numpy()[0]

    # --- SCALING ---
    pts_h1 = []
    for k in range(0, 8, 2):
        x = int(p1[k] * w_orig)
        y = int(p1[k+1] * h_orig)
        pts_h1.append((x, y))
        
    scale_x = w_orig / IMG_SIZE_MODEL
    scale_y = h_orig / IMG_SIZE_MODEL
    
    pts_h2 = []
    for ch in range(4):
        mx, my = get_coords(p2[ch])
        pts_h2.append((int(mx * scale_x), int(my * scale_y)))
        
    pts_h3 = []
    for ch in range(4):
        mx, my = get_coords(p3[ch])
        pts_h3.append((int(mx * scale_x), int(my * scale_y)))

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(f"Model Comparison: {os.path.basename(img_path)}", fontsize=16)

    def plot_on_ax(ax, points, color, marker, title):
        ax.imshow(img_orig)
        ax.set_title(title)
        ax.axis('off')
        
        for i, p in enumerate(points):
            ax.plot(p[0], p[1], marker=marker, color=color, markersize=10, markeredgewidth=2, markeredgecolor='white')

        ax.plot([points[0][0], points[1][0]], [points[0][1], points[1][1]], color=color, linestyle='-', linewidth=2, alpha=0.7)
        ax.plot([points[2][0], points[3][0]], [points[2][1], points[3][1]], color=color, linestyle='-', linewidth=2, alpha=0.7)

    # Plot 1: H1 (ResNet)
    plot_on_ax(axes[0], pts_h1, 'blue', 's', "Hypothesis 1 (ResNet Baseline)")

    # Plot 2: H2 (U-Net)
    plot_on_ax(axes[1], pts_h2, 'orange', 'o', "Hypothesis 2 (U-Net Heatmaps)")

    # Plot 3: H3 (Attention)
    plot_on_ax(axes[2], pts_h3, 'red', 'o', "Hypothesis 3 (Attention Final)")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Fetal Head Landmark Detection Models")
    parser.add_argument("--image", type=str, help="Path to the image file")
    args = parser.parse_args()
    
    h1, h2, h3 = load_models()
    
    if args.image:
        test_image(args.image, h1, h2, h3)
    else:
        print("\nUsage: python Tester.py --image path/to/image.png")
        print("Please provide an image path argument.")