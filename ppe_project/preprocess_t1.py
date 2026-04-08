import csv
import os
import shutil

# Paths
t1_dir = r'C:\Users\Osama\Desktop\ppe_project\ppe_project\dataset\train\train\t1\train'
csv_file = os.path.join(t1_dir, '_annotations.csv')
output_labels_dir = os.path.join(t1_dir, 'labels')
target_images_dir = r'C:\Users\Osama\Desktop\ppe_project\ppe_project\dataset\train\train\train\images'
target_labels_dir = r'C:\Users\Osama\Desktop\ppe_project\ppe_project\dataset\train\train\train\labels'

# Create temp labels dir
os.makedirs(output_labels_dir, exist_ok=True)

# Class Mapping
# 0: helmet, 1: shoes, 2: vest
mapping = {
    'Safety Vest': 2
}

print("🔄 Converting annotations...")

annotations = {}

with open(csv_file, 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        filename = row['filename']
        label = row['class']
        
        if label not in mapping:
            continue
            
        class_id = mapping[label]
        
        # Coordinates
        w = float(row['width'])
        h = float(row['height'])
        xmin = float(row['xmin'])
        ymin = float(row['ymin'])
        xmax = float(row['xmax'])
        ymax = float(row['ymax'])
        
        # YOLO format: class_id x_center y_center width height (normalized)
        dw = 1.0 / w
        dh = 1.0 / h
        x_center = (xmin + xmax) / 2.0 * dw
        y_center = (ymin + ymax) / 2.0 * dh
        box_w = (xmax - xmin) * dw
        box_h = (ymax - ymin) * dh
        
        if filename not in annotations:
            annotations[filename] = []
        
        annotations[filename].append(f"{class_id} {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}")

# Write .txt files
for filename, boxes in annotations.items():
    txt_filename = os.path.splitext(filename)[0] + '.txt'
    with open(os.path.join(output_labels_dir, txt_filename), 'w') as f:
        f.write('\n'.join(boxes))

print(f"✅ Generated {len(annotations)} label files.")

# Merge files
print("🚚 Merging data to training directory...")
moved_count = 0
for filename in annotations.keys():
    # Copy Image
    src_img = os.path.join(t1_dir, filename)
    dst_img = os.path.join(target_images_dir, filename)
    
    # Copy Label
    txt_filename = os.path.splitext(filename)[0] + '.txt'
    src_lbl = os.path.join(output_labels_dir, txt_filename)
    dst_lbl = os.path.join(target_labels_dir, txt_filename)
    
    if os.path.exists(src_img):
        shutil.copy2(src_img, dst_img)
        shutil.copy2(src_lbl, dst_lbl)
        moved_count += 1

print(f"🎉 Successfully merged {moved_count} images and labels to the main dataset!")
