from ultralytics import YOLO
import os

def main():
    # Path to the data yaml file
    data_yaml = "dataset/data_custom.yaml"
    
    # Load the YOLOv8n model
    model = YOLO("yolov8n.pt")
    
    # Train the model
    print("Starting YOLOv8 training on GPU...")
    results = model.train(
        data=data_yaml,
        epochs=50,
        imgsz=640,
        batch=16, # Increased batch size for GPU
        name="pcos_follicle_detection",
        device=0, # Use GPU
        workers=4 # Can use multiple workers on GPU + venv
    )
    
    print("Training complete!")
    print(f"Model saved to: {results.save_dir}")

if __name__ == "__main__":
    main()
