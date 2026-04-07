import streamlit as st
import cv2
from ultralytics import YOLO
import time
from datetime import datetime

st.set_page_config(page_title="AI Safety Command Center", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700&family=Rajdhani:wght@300;500;700&display=swap');
    body, [class*="css"] { font-family: 'Rajdhani', sans-serif; background-color: #03070b !important; color: #e0e6ed; }
    .stApp { background: #03070b; }
    .header-bar { background: #0a111a; padding: 15px; border-bottom: 2px solid #00C9FF; display: flex; justify-content: space-between; align-items: center; }
    .header-title { font-family: 'Orbitron', sans-serif; font-size: 1.6rem; color: #00C9FF; text-shadow: 0 0 15px rgba(0,201,255,0.4); }
    .stat-card { background: #0d1520; border-left: 4px solid #00C9FF; padding: 18px; border-radius: 5px; margin-bottom: 10px; }
    .stat-value { font-family: 'Orbitron', sans-serif; font-size: 2rem; font-weight: 700; color: #92FE9D; }
    .stat-label { color: #64748b; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 2px; }
    .stButton>button { background: linear-gradient(90deg, #00C9FF, #92FE9D); color: #000; border: none; border-radius: 5px; font-family: 'Orbitron', sans-serif; font-weight: 700; height: 50px; width: 100%; }
    .stButton>button:hover { transform: scale(1.02); box-shadow: 0 0 20px rgba(0,201,255,0.5); }
</style>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="header-bar">
    <div style="color:#00C9FF; font-family:Orbitron; font-size:11px;">📡 AI MONITORING ACTIVE</div>
    <div class="header-title">نظام مراقبة السلامة بالذكاء الاصطناعي</div>
    <div style="color:#64748b; font-family:Orbitron;">{datetime.now().strftime('%Y-%m-%d %H:%M')}</div>
</div>
""", unsafe_allow_html=True)

# تنبيه صوتي
def play_alarm():
    st.components.v1.html("""
        <script>
        var ctx = new (window.AudioContext || window.webkitAudioContext)();
        var osc = ctx.createOscillator();
        var gain = ctx.createGain();
        osc.type = "sawtooth";
        osc.frequency.setValueAtTime(880, ctx.currentTime);
        gain.gain.setValueAtTime(0.3, ctx.currentTime);
        osc.connect(gain); gain.connect(ctx.destination);
        osc.start(); setTimeout(function(){ osc.stop(); ctx.close(); }, 400);
        </script>
    """, height=0)

@st.cache_resource
def load_models():
    person = YOLO("yolov8n.pt")
    ppe_old = YOLO("runs/detect/runs/ppe_train_new_vest2/weights/best.pt")
    ppe_new = YOLO("runs/detect/runs/ppe_finetuned_helmet/weights/best.pt")
    return person, ppe_old, ppe_new

person_model, ppe_old, ppe_new = load_models()

col_cam, col_data = st.columns([2.2, 1])

with col_cam:
    FRAME_BOX = st.image([])
    if 'run_camera' not in st.session_state: st.session_state.run_camera = False
    def toggle(): st.session_state.run_camera = not st.session_state.run_camera
    st.button("SCAN SYSTEM START / STOP", on_click=toggle)

with col_data:
    people_ph = st.empty()
    safety_ph = st.empty()
    activity_ph = st.empty()
    st.markdown("<h5 style='color:#ff4d4d;'>🚨 RECENT INCIDENTS</h5>", unsafe_allow_html=True)
    alerts_ph = st.empty()

def is_inside(p, b):
    return not (min(p[2],b[2]) < max(p[0],b[0]) or min(p[3],b[3]) < max(p[1],b[1]))

# أسماء السترة والخوذة والحذاء في المودل القديم
VEST_NAMES  = {"vest", "safety-vest", "reflective-vest", "yelek", "protective_suit",
               "safety vest - v 1 2023-11-19 5-12pm", "no-vest", "no_vest"}
HELMET_NAMES = {"helmet", "hard-hat", "hardhat"}
SHOES_NAMES  = {"shoes", "safety-boot", "boots"}

# الكلاسات السلبية التي يجب تجاهلها
NEGATIVE = {"no-helmet", "no_helmet", "no helmet", "no-vest", "no_vest", "no vest"}

if st.session_state.run_camera:
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    if not cap.isOpened(): cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    last_alerts = []
    frame_count  = 0
    last_boxes   = []

    while cap.isOpened() and st.session_state.run_camera:
        ret, frame = cap.read()
        if not ret: break

        frame_count += 1

        if frame_count % 3 == 0:
            p_res = person_model.predict(frame, conf=0.4, classes=[0], verbose=False)

            combined = []
            # المودل القديم - يستخدم الأسماء
            for r in ppe_old.predict(frame, conf=0.15, verbose=False): # نبدأ بـ 0.15 ونفلتر لاحقاً
                for box in r.boxes:
                    name = ppe_old.names[int(box.cls[0])].lower()
                    conf = float(box.conf[0])
                    # فلترة ذكية: إذا كانت سترة اطلب ثقة عالية، إذا خوذة اطلب ثقة منخفضة
                    is_vest = any(x in name for x in ["vest", "yelek", "suit"])
                    if (is_vest and conf >= 0.55) or (not is_vest and conf >= 0.15):
                        if name not in NEGATIVE:
                            combined.append({"name": name, "cls": -1, "coords": box.xyxy[0].tolist()})

            # المودل الجديد - خبير الخوذ بامتياز
            for r in ppe_new.predict(frame, conf=0.15, verbose=False):
                for box in r.boxes:
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    # إذا كانت خوذة (0) اطلب ثقة منخفضة جداً
                    if (cls == 0 and conf >= 0.15) or (cls != 0 and conf >= 0.40):
                        combined.append({"name": ppe_new.names[cls].lower(), "cls": cls, "coords": box.xyxy[0].tolist()})

            last_boxes = combined
            p_res_used = p_res
        else:
            p_res_used = person_model.predict(frame, conf=0.4, classes=[0], verbose=False)
            combined   = last_boxes

        frame_draw = frame.copy()
        scores = []
        any_danger = False

        for p_box in p_res_used[0].boxes:
            b = p_box.xyxy[0].tolist()

            owned_names = set()
            owned_cls   = set()
            for item in combined:
                if is_inside(b, item["coords"]):
                    owned_names.add(item["name"])
                    if item["cls"] >= 0:
                        owned_cls.add(item["cls"])

            s = 0
            # السترة: اسم مشابه من المودل القديم أو class=2 من المودل الجديد
            has_vest   = (2 in owned_cls) or bool(owned_names & VEST_NAMES)
            has_helmet = (0 in owned_cls) or bool(owned_names & HELMET_NAMES)
            has_shoes  = (1 in owned_cls) or bool(owned_names & SHOES_NAMES)

            if has_vest:   s += 50
            if has_helmet: s += 30
            if has_shoes:  s += 20

            scores.append(s)
            if s == 0: any_danger = True

            clr = (0,255,0) if s==100 else (255,150,0) if s>55 else (0,255,255) if s==50 else (0,165,255) if s==30 else (0,0,255)
            cv2.rectangle(frame_draw, (int(b[0]),int(b[1])), (int(b[2]),int(b[3])), clr, 2)
            cv2.putText(frame_draw, f"SAFE: {s}%", (int(b[0]), int(b[1])-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, clr, 2)

        count = len(scores)
        avg   = sum(scores)/count if count > 0 else 0

        people_ph.markdown(f"<div class='stat-card'><div class='stat-value'>{count}</div><div class='stat-label'>Personnel</div></div>", unsafe_allow_html=True)
        safety_ph.markdown(f"<div class='stat-card' style='border-color:{'#92FE9D' if avg>80 else '#ff4d4d'}'><div class='stat-value' style='color:{'#92FE9D' if avg>80 else '#ff4d4d'}'>{int(avg)}%</div><div class='stat-label'>Area Safety</div></div>", unsafe_allow_html=True)
        activity_ph.markdown(f"<div class='stat-card'><div class='stat-value' style='color:#00C9FF'>{min(100,count*15)}%</div><div class='stat-label'>Activity</div></div>", unsafe_allow_html=True)

        if any_danger:
            play_alarm()
            msg = f"{datetime.now().strftime('%H:%M:%S')} - Breach: No PPE Detected"
            if not last_alerts or last_alerts[0] != msg:
                last_alerts.insert(0, msg)

        alert_html = "<div style='background:#10141a; padding:10px; border-radius:5px; height:110px; overflow-y:auto;'>"
        for al in last_alerts[:5]:
            alert_html += f"<p style='color:#ff4d4d; font-size:12px; margin:4px 0;'>⚠ {al}</p>"
        alerts_ph.markdown(alert_html + "</div>", unsafe_allow_html=True)

        FRAME_BOX.image(cv2.cvtColor(frame_draw, cv2.COLOR_BGR2RGB))
        time.sleep(0.01)

    cap.release()
else:
    st.info("SCANNER STANDBY. PRESS BUTTON TO ACTIVATE.")