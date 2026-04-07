import cv2
from ultralytics import YOLO

print("=== تشخيص المودل ===")

# نجرب المودلين
models_to_test = [
    "runs/detect/runs/ppe_finetuned_helmet/weights/best.pt",
    "runs/detect/runs/ppe_train_new_vest2/weights/best.pt",
]

for model_path in models_to_test:
    try:
        model = YOLO(model_path)
        print(f"\n✅ المودل: {model_path}")
        print(f"   الكلاسات (Names): {model.names}")
    except Exception as e:
        print(f"\n❌ فشل تحميل: {model_path} - {e}")

print("\n=== فتح الكاميرا للاختبار ===")
model = YOLO("runs/detect/runs/ppe_finetuned_helmet/weights/best.pt")
print(f"كلاسات المودل المستخدم: {model.names}")

cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

print("سيظهر كل ما يكتشفه المودل هنا...")
print("اضغط Q للخروج\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.predict(frame, conf=0.3, verbose=False)

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            name = model.names[cls_id]
            print(f"  🔍 رصد: [{cls_id}] {name} - ثقة: {conf:.2f}")

    annotated = results[0].plot()
    cv2.imshow("DEBUG - ما يراه المودل", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
