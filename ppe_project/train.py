import os
from ultralytics import YOLO

# ============================================
# Phase 2: Fine-Tuning with New Comprehensive Dataset
# ============================================

print("🚀 Starting the unified training session...")

# Use the previous model to 'link' the past information
# We use ppe_train3 as the baseline
base_weights = r'c:\Users\Osama\Desktop\ppe_project\ppe_project\runs\detect\runs\ppe_train3\weights\best.pt'

if not os.path.exists(base_weights):
    print(f"⚠️ Could not find {base_weights}, starting from yolov8n.pt")
    model = YOLO('yolov8n.pt')
else:
    print(f"🔗 Loading past knowledge from: {base_weights}")
    model = YOLO(base_weights)

# Start Fine-tuning
# We point to the NEW data.yaml which has correctly mapped paths
model.train(
    data=r'c:\Users\Osama\Desktop\ppe_project\ppe_project\dataset\data.yaml',
    epochs=100,           # Sufficient epochs for deep learning
    imgsz=640,            # Standard image size
    batch=16,             # Optimized batch size
    patience=20,          # Stop early if no improvement
    project='runs/detect',
    name='ppe_combined_v1',
    exist_ok=True
)

print("\n✅ Training sequence finished!")
print("The updated model is located at:")
print("runs/detect/ppe_combined_v1/weights/best.pt")