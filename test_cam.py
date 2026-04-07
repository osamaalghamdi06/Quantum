import cv2
from ultralytics import YOLO

# تم تعديل المسار ليشير إلى المودل الخاص بك بعد انتهاء التدريب!
model = YOLO('runs/detect/runs/ppe_train3/weights/best.pt')

print("جاري فتح الكاميرا الخارجية (USB)...")
# الكاميرا الأساسية للابتوب تكون 0، بينما الكاميرا الخارجية عبر USB تكون غالباً 1 وأحياناً 2
cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("الكاميرا رقم 1 لم تعمل، جاري تجربة رقم 2...")
    cap = cv2.VideoCapture(2)
    
if not cap.isOpened():
    print("خطأ: الكاميرا لا تعمل أو غير متصلة 확인!")
    exit()

print("اضغط على حرف 'q' باللغة الإنجليزية للإغلاق.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # إجراء الفحص باستخدام مودل السلامة الذي دربته
    results = model.predict(frame, conf=0.5, show=False)

    # قائمة لتخزين الأشياء المكتشفة في اللحظة الحالية (الخوذة، الحذاء، السترة)
    detected_classes = []
    
    for result in results:
        for box in result.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]
            detected_classes.append(label)

    # حساب نسبة الالتزام بالسلامة بناءً على الأهمية التي طلبتها
    score = 0
    if "helmet" in detected_classes:
        score += 50
    if "vest" in detected_classes:
        score += 30
    if "shoes" in detected_classes:
        score += 20

    # تحديد مستوى الأمان واللون بناءً على النسبة
    if score >= 99.0:
        status_text = "Safety: 100% - Fully Compliant"
        color = (0, 255, 0) # أخضر (آمن جداً)
    elif score >= 66.0:
        status_text = f"Safety: {int(score)}% - Partial"
        color = (0, 255, 255) # أصفر (التزام جزئي)
    elif score > 0:
        status_text = f"Safety: {int(score)}% - Low"
        color = (0, 165, 255) # برتقالي (التزام ضعيف)
    else:
        status_text = "Safety: 0% - NOT SAFE!"
        color = (0, 0, 255) # أحمر (غير ملتزم أبداً)

    # رسم المربعات حول الأشياء التي اكتشفها (سيقوم المودل بكتابة helmet أو vest)
    annotated_frame = results[0].plot()

    # كتابة النسبة المئوية ومستوى الأمان في أعلى الكاميرا
    cv2.putText(annotated_frame, status_text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3, cv2.LINE_AA)

    # عرض نافذة الكاميرا
    cv2.imshow("PPE Live Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
