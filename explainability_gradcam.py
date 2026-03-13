import cv2
import numpy as np
import torch
from ultralytics import YOLO
import matplotlib.pyplot as plt

class YOLOV8GradCAM:
    def __init__(self, model_path, layer_name):
        self.model = YOLO(model_path)
        self.layer_name = layer_name
        self.activations = None
        self.gradients = None
        
        # Hooks for activations and gradients
        for name, module in self.model.model.named_modules():
            if name == layer_name:
                module.register_forward_hook(self.save_activation)
                module.register_backward_hook(self.save_gradient)
                break

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate_heatmap(self, image_path, target_class=0):
        img = cv2.imread(image_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Inference
        results = self.model(image_path)
        
        # Simple visualization of detection first
        res_plot = results[0].plot()
        cv2.imwrite("detection_test.jpg", res_plot)
        
        if self.activations is None:
            print("Error: No activations captured. check layer name.")
            return

        # Handle tuple output if targeting the Detect head
        act = self.activations
        if isinstance(act, (list, tuple)):
            act = act[0] # Take the first scale's feature map
            
        feature_map = act.detach().cpu().numpy()[0]
        heatmap = np.mean(feature_map, axis=0)
        heatmap = np.maximum(heatmap, 0)
        heatmap /= (np.max(heatmap) + 1e-8)
        
        heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        
        superimposed_img = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)
        cv2.imwrite("gradcam_result.jpg", superimposed_img)
        print("Generated: detection_test.jpg and gradcam_result.jpg")

if __name__ == "__main__":
    # model.model.15 is a C2f layer in the neck, good for localized features
    cam = YOLOV8GradCAM("final_pcos_model.pt", "model.15") 
    sample_img = r"dataset\test\images\353_jpg.rf.00463013cee42b85b386e998314035fe.jpg"
    cam.generate_heatmap(sample_img)
