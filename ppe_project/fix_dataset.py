import os
import pandas as pd
from PIL import Image

# Mapping Configuration
# Original ID -> Target ID
# 0: helmet, 1: shoes, 2: vest
CLASS_MAPPING = {
    "8": "0", "17": "0",  # Helment
    "13": "1",           # Shoes (Safety-Boot)
    "12": "2", "14": "2", "15": "2", "16": "2", "22": "2", "23": "2", "24": "2" # Vest variations
}

DATASET_ROOT = r"C:\Users\Osama\Desktop\ppe_project\ppe_project\dataset"
TRAIN_LABELS = os.path.join(DATASET_ROOT, "train", "train", "train", "labels")
VALID_LABELS = os.path.join(DATASET_ROOT, "valid", "valid", "labels")

T1_CSV = os.path.join(DATASET_ROOT, "train", "train", "t1", "train", "_annotations.csv")
T1_IMAGES_DIR = os.path.join(DATASET_ROOT, "train", "train", "t1", "train")
TRAIN_IMAGES_TARGET = os.path.join(DATASET_ROOT, "train", "train", "train", "images")

def process_yolo_labels(labels_dir):
    print(f"Processing labels in: {labels_dir}")
    if not os.path.exists(labels_dir):
        print(f"Directory not found: {labels_dir}")
        return

    count = 0
    for filename in os.listdir(labels_dir):
        if filename.endswith(".txt"):
            file_path = os.path.join(labels_dir, filename)
            with open(file_path, 'r') as f:
                lines = f.readlines()
            
            new_lines = []
            for line in lines:
                parts = line.split()
                if not parts: continue
                old_id = parts[0]
                if old_id in CLASS_MAPPING:
                    parts[0] = CLASS_MAPPING[old_id]
                    new_lines.append(" ".join(parts) + "\n")
            
            # Sub-case: Even if file becomes empty, we might keep it or delete it. 
            # YOLO likes having the file even if empty (background image).
            with open(file_path, 'w') as f:
                f.writelines(new_lines)
            count += 1
    print(f"Updated {count} label files.")

def convert_t1_to_yolo():
    print(f"Processing t1 dataset: {T1_CSV}")
    if not os.path.exists(T1_CSV):
        print("T1 CSV not found.")
        return

    df = pd.read_csv(T1_CSV)
    # Group by filename
    grouped = df.groupby('filename')
    
    count = 0
    for filename, group in grouped:
        # 1. Copy Image
        src_img = os.path.join(T1_IMAGES_DIR, filename)
        dst_img = os.path.join(TRAIN_IMAGES_TARGET, filename)
        
        if not os.path.exists(src_img):
            continue
            
        # Get image size (assuming 640x640 based on common roboflow exports, but checking is safer)
        with Image.open(src_img) as img:
            w, h = img.size
        
        # 2. Extract Label
        label_filename = os.path.splitext(filename)[0] + ".txt"
        label_path = os.path.join(TRAIN_LABELS, label_filename)
        
        yolo_lines = []
        for _, row in group.iterrows():
            # Only Class "Safety Vest" -> 2
            if row['class'] == "Safety Vest":
                # Convert bbox to YOLO format (normalized center x, y, width, height)
                xmin, ymin, xmax, ymax = row['xmin'], row['ymin'], row['xmax'], row['ymax']
                bw = (xmax - xmin) / w
                bh = (ymax - ymin) / h
                bx = (xmin + xmax) / (2 * w)
                by = (ymin + ymax) / (2 * h)
                yolo_lines.append(f"2 {bx:.6f} {by:.6f} {bw:.6f} {bh:.6f}\n")
        
        # Write label
        if yolo_lines:
            # Check if file exists (merge if multi-source, but here we just write new)
            # Use append mode just in case there's already data? No, t1 is separate files.
            with open(label_path, 'a') as f:
                f.writelines(yolo_lines)
            
            # Copy image ONLY if labels exist (optional, but keeps train set clean)
            if not os.path.exists(dst_img):
                Image.open(src_img).save(dst_img)
            count += 1

    print(f"Integrated {count} images from t1.")

def clean_caches():
    print("Cleaning labels.cache files...")
    for root, dirs, files in os.walk(DATASET_ROOT):
        for file in files:
            if file == "labels.cache":
                p = os.path.join(root, file)
                os.remove(p)
                print(f"Removed: {p}")

if __name__ == "__main__":
    # Fix existing labels
    process_yolo_labels(TRAIN_LABELS)
    process_yolo_labels(VALID_LABELS)
    
    # Integrate T1
    convert_t1_to_yolo()
    
    # Clean cache to force re-scan
    clean_caches()
    
    print("Done! Dataset fixed and t1 integrated.")
