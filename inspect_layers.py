from ultralytics import YOLO
import torch

model = YOLO("final_pcos_model.pt")

print("--- YOLOv8 Model Architecture Layers ---")
for name, module in model.model.named_modules():
    # Only show top-level layers in the neck/head areas for clarity
    if name.startswith("model.") and name.count('.') == 1:
        print(f"Layer Name: {name:<20} | Type: {type(module).__name__}")

print("\n--- Summary of Detection Neck ---")
# Usually layers 15, 18, 21 are the C2f blocks at different scales
detect_modules = [m for n, m in model.model.named_modules() if "Detect" in type(m).__name__]
if detect_modules:
    print(f"Detect Head found. Targeting neck outputs for CAM...")
