import torch
import torch.nn as nn
import numpy as np
import cv2
import matplotlib.pyplot as plt
import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from Assets.models import SimpleUNet, AttentionUNet, get_resnet_model
    import segmentation_models_pytorch as smp
    from albumentations.pytorch import ToTensorV2
    import albumentations as A
except ImportError as e:
    print(f"Error importing modules: {e}")
    sys.exit(1)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 256
WEIGHTS_PATHS = {
    "H1": "Model Weights/hypothesis_1.pth",
    "H2": "Model Weights/hypothesis_2.pth",
    "H3": "Model Weights/hypothesis_3.pth",
    "H4": "Model Weights/hypothesis_4_finetuned.pth",
    "H5": "Model Weights/hypothesis_5_final.pth"
}

def load_weights_safe(model, path):
    if not os.path.exists(path):
        return None
    try:
        state_dict = torch.load(path, map_location=DEVICE)
        if list(state_dict.keys())[0].startswith('module.'):
            state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        model.load_state_dict(state_dict)
        print(f"✅ Loaded: {path}")
        return model.to(DEVICE).eval()
    except Exception as e:
        print(f"❌ Error loading {path}: {e}")
        return None

def extract_biometry_points(mask_pred):
    mask_u8 = (mask_pred * 255).astype(np.uint8)
    kernel = np.ones((5,5), np.uint8)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)
    
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return None, None
    c = max(contours, key=cv2.contourArea)
    if len(c) < 5: return None, None
    
    (xc, yc), (MA, ma), angle = cv2.fitEllipse(c)
    rad_angle = np.deg2rad(angle)
    
    ofd_vec = np.array([np.sin(rad_angle), -np.cos(rad_angle)])
    bpd_vec = np.array([np.cos(rad_angle), np.sin(rad_angle)])
    
    def get_intersection(center, vector, contour_mask):
        h, w = contour_mask.shape
        line_mask = np.zeros_like(contour_mask)
        p1 = (int(center[0] - vector[0] * 1000), int(center[1] - vector[1] * 1000))
        p2 = (int(center[0] + vector[0] * 1000), int(center[1] + vector[1] * 1000))
        cv2.line(line_mask, p1, p2, 255, 1)
        
        intersection = cv2.bitwise_and(line_mask, contour_mask)
        y_idxs, x_idxs = np.where(intersection > 0)
        
        if len(x_idxs) == 0: return None, None
        
        points = np.column_stack((x_idxs, y_idxs))
        projections = points.dot(vector)
        return tuple(points[np.argmin(projections)]), tuple(points[np.argmax(projections)])

    ofd_pts = get_intersection((xc, yc), ofd_vec, mask_u8)
    bpd_pts = get_intersection((xc, yc), bpd_vec, mask_u8)
    
    if ofd_pts[0] is None or bpd_pts[0] is None: return None, None
    return bpd_pts, ofd_pts

def create_clinical_overlay(img_rgb, mask, bpd, ofd):
    overlay = img_rgb.copy()
    overlay[mask == 1] = [255, 255, 0] 
    blended = cv2.addWeighted(overlay, 0.4, img_rgb, 0.6, 0)
    
    if bpd and ofd:
        p1, p2 = bpd
        p3, p4 = ofd
        cv2.line(blended, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (0, 0, 255), 2)
        cv2.line(blended, (int(p3[0]), int(p3[1])), (int(p4[0]), int(p4[1])), (0, 255, 0), 2)
        
        bpd_len = np.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)
        ofd_len = np.sqrt((p3[0]-p4[0])**2 + (p3[1]-p4[1])**2)
        
        cv2.putText(blended, f"BPD:{bpd_len:.1f}", (int(p1[0]), int(p1[1])-5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        cv2.putText(blended, f"OFD:{ofd_len:.1f}", (int(p3[0]), int(p3[1])-5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return blended

def preprocess(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None: raise ValueError(f"Could not read {image_path}")
    
    transform = A.Compose([
        A.Resize(height=IMAGE_SIZE, width=IMAGE_SIZE),
        A.Normalize(mean=(0.0,), std=(1.0,)),
        ToTensorV2(),
    ])
    
    augmented = transform(image=img)["image"]
    tensor = augmented.float().unsqueeze(0).to(DEVICE)
    img_rgb = cv2.cvtColor(cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE)), cv2.COLOR_GRAY2RGB)
    return tensor, img_rgb

def run_test(image_path):
    print(f"\n--- Testing: {image_path} ---")
    input_tensor, img_rgb = preprocess(image_path)

    models = {}
    
    models["H1: Simple U-Net"] = load_weights_safe(SimpleUNet(), WEIGHTS_PATHS["H1"])
    models["H2: Attention U-Net"] = load_weights_safe(AttentionUNet(), WEIGHTS_PATHS["H2"])
    
    models["H3: ResNet34"] = load_weights_safe(get_resnet_model(), WEIGHTS_PATHS["H3"])
    models["H4: Fine-Tuned"] = load_weights_safe(get_resnet_model(), WEIGHTS_PATHS["H4"])
    models["H5: Polished"] = load_weights_safe(get_resnet_model(), WEIGHTS_PATHS["H5"])

    valid_models = {k: v for k, v in models.items() if v is not None}
    
    if not valid_models:
        print("No weights found. Please train models first.")
        return

    cols = 1 + len(valid_models)
    fig, axes = plt.subplots(1, cols, figsize=(4 * cols, 5))
    if cols == 1: axes = [axes]
    
    axes[0].imshow(img_rgb); axes[0].set_title("Original"); axes[0].axis('off')
    
    for i, (name, model) in enumerate(valid_models.items()):
        with torch.no_grad():
            pred = (torch.sigmoid(model(input_tensor)) > 0.5).cpu().numpy()[0, 0]
            
        bpd, ofd = extract_biometry_points(pred)
        vis = create_clinical_overlay(img_rgb, pred, bpd, ofd)
        
        ax = axes[i+1]
        ax.imshow(vis); ax.set_title(name); ax.axis('off')
        
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True)
    args = parser.parse_args()
    run_test(args.image)