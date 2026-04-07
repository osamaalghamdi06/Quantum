import os
from ultralytics import YOLO

# ============================================
# الخطوة 1: تنظيف ملفات التسميات
# نبقي فقط الفئة 0 (helmet) ونحذف الفئة 1 (no helmet)
# ============================================

print("🧹 جاري تنظيف ملفات التسميات...")

labels_path = r'c:\Users\Osama\Desktop\ppe_project\ppe_project\dataset\archive\labels\labels'

count_removed = 0
count_files = 0

for filename in os.listdir(labels_path):
    if filename.endswith('.txt') and filename != 'classes.txt':
        filepath = os.path.join(labels_path, filename)
        with open(filepath, 'r') as f:
            lines = f.readlines()
        # نبقي فقط الأسطر التي تبدأ بـ 0 (helmet فقط)
        clean_lines = [l for l in lines if l.strip().startswith('0 ')]
        removed = len(lines) - len(clean_lines)
        count_removed += removed
        count_files += 1
        with open(filepath, 'w') as f:
            f.writelines(clean_lines)

print(f"✅ تم تنظيف {count_files} ملف، وحُذفت {count_removed} تسمية خاطئة (no helmet)")
print()

# ============================================
# الخطوة 2: Fine-Tuning على الصور الجديدة
# ============================================

print("🚀 بدء التدريب على الصور الجديدة...")

model = YOLO(r'c:\Users\Osama\Desktop\ppe_project\ppe_project\runs\detect\runs\ppe_train_new_vest2\weights\best.pt')

model.train(
    data=r'c:\Users\Osama\Desktop\ppe_project\ppe_project\dataset\archive\data.yaml',
    epochs=20,
    imgsz=640,
    batch=8,
    lr0=0.0001,     # سرعة تعلم بطيئة = لا ينسى السترة والحذاء
    lrf=0.01,
    freeze=10,      # تجميد الطبقات العميقة = الذاكرة القديمة محمية
    project='runs',
    name='ppe_finetuned_helmet',
    patience=10,
)

print("\n✅ انتهى التدريب! المودل الجديد في:")
print("runs/detect/runs/ppe_finetuned_helmet/weights/best.pt")