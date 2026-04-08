import streamlit as st
import cv2
from ultralytics import YOLO
import time
from datetime import datetime

st.set_page_config(page_title="Industrial AI Safety Console", layout="wide", initial_sidebar_state="collapsed")

# تصميم CSS لغرفة العمليات الأفقية (المبتكرة)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700&family=Rajdhani:wght@300;500;700&display=swap');
    body, [class*="css"] { font-family: 'Rajdhani', sans-serif; background-color: #03070b !important; color: #e0e6ed; }
    .stApp { background: #03070b; }
    
    /* لوحة التحكم الأفقية الحصرية */
    .horizontal-ctrl { background: #0a111a; padding: 10px; border-bottom: 2px solid #00C9FF; display: flex; gap: 15px; align-items: center; justify-content: center; margin-bottom: 20px; box-shadow: 0 4px 10px rgba(0,0,0,0.5); }
    .btn-group { display: flex; gap: 8px; }
    
    /* الشريط المعلوماتي فوق الكاميرا */
    .cam-header-strip { background: rgba(0, 201, 255, 0.15); border: 1px solid #1e3a5f; border-bottom: none; border-radius: 6px 6px 0 0; padding: 5px 15px; display: flex; justify-content: space-between; font-family: 'Orbitron'; font-size: 11px; }
    .cam-name-tag { color: #00C9FF; font-weight: bold; }
    .cam-stat-tag { color: #92FE9D; }
    
    .cam-frame-container { border: 1px solid #1e3a5f; border-radius: 0 0 6px 6px; background: #000; overflow: hidden; margin-bottom: 20px; }

    /* الشريط الإحصائي السفلي الموحد */
    .footer-analytics { position: fixed; bottom: 0; left: 0; width: 100%; background: #0a111a; border-top: 2px solid #00C9FF; padding: 8px 30px; display: flex; justify-content: space-between; z-index: 1000; box-shadow: 0 -4px 15px rgba(0,0,0,0.6); }
    .global-metric { display: flex; gap: 40px; align-items: center; }
    .metric-item { display: flex; flex-direction: column; align-items: center; }
    .metric-val { font-family: 'Orbitron'; font-size: 1.2rem; color: #92FE9D; line-height: 1; }
    .metric-lbl { font-size: 0.6rem; color: #64748b; letter-spacing: 1px; text-transform: uppercase; }
</style>
""", unsafe_allow_html=True)

# تنبيه صوتي
def play_alarm():
    alarm_html = """<iframe src="about:blank" allow="autoplay" style="display:none"></iframe>
    <script>
        var ctx = new (window.AudioContext || window.webkitAudioContext)();
        var osc = ctx.createOscillator(); var gain = ctx.createGain();
        osc.type = "sawtooth"; osc.frequency.setValueAtTime(880, ctx.currentTime);
        gain.gain.setValueAtTime(0.1, ctx.currentTime);
        osc.connect(gain); gain.connect(ctx.destination);
        osc.start(); setTimeout(function(){ osc.stop(); ctx.close(); }, 200);
    </script>"""
    st.components.v1.html(alarm_html, height=0)

@st.cache_resource
def load_models():
    p = YOLO("yolov8n.pt")
    old = YOLO("runs/detect/runs/ppe_train_new_vest2/weights/best.pt")
    new = YOLO("runs/detect/runs/ppe_finetuned_helmet/weights/best.pt")
    return p, old, new

p_model, ppe_old, ppe_new = load_models()

V_NAMES = {"vest", "safety-vest", "reflective-vest", "yelek", "protective_suit", "safety vest"}
H_NAMES = {"helmet", "hard-hat", "hardhat"}
S_NAMES = {"shoes", "safety-boot", "boots"}
NEG = {"no-helmet", "no_helmet", "no-vest", "no_vest"}

def is_inside(p, b):
    return not (min(p[2],b[2]) < max(p[0],b[0]) or min(p[3],b[3]) < max(p[1],b[1]))

# شريط الهيدر العلوي
st.markdown(f"""<div style='text-align:center; padding:10px; font-family:Orbitron; color:#00C9FF; font-size:1.2rem;'>AI SAFETY COMMAND CONSOLE v3.5</div>""", unsafe_allow_html=True)

if 'active' not in st.session_state: st.session_state.active = False
if 'focus_id' not in st.session_state: st.session_state.focus_id = None

# 1. لوحة التحكم الأفقية في الأعلى
st.markdown("<div class='horizontal-ctrl'>", unsafe_allow_html=True)
col_btns = st.columns([1.5, 1, 1, 1, 2])
with col_btns[0]:
    if st.button("▶ ACTIVATE SCANNER", use_container_width=True): st.session_state.active = True
with col_btns[1]:
    if st.button("⏹ STANDBY", use_container_width=True): st.session_state.active = False
with col_btns[2]:
    if st.button("CAM 01", use_container_width=True): st.session_state.focus_id = 0
with col_btns[3]:
    st.markdown(f"<p style='color:#64748b; font-size:12px; margin-top:8px;'>LAST SYNC: {datetime.now().strftime('%H:%M:%S')}</p>", unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)

# المخرجات الرئيسية
display_area = st.empty()
footer_area = st.empty()

# إعدادات الكاميرات المتقدمة في الشريط الجانبي
with st.sidebar:
    st.markdown("### 🖥️ CAMERA MONITORING CENTER")
    
    # ميزة ماسح الكاميرات
    if st.button("🔍 SCAN AVAILABLE CAMERAS"):
        st.write("Checking indices 0-8...")
        available = []
        for i in range(8):
            test_cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            if test_cap.isOpened():
                ret, img = test_cap.read()
                if ret:
                    available.append(i)
                    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption=f"CAMERA INDEX: {i}", width=150)
                test_cap.release()
        if not available: st.warning("No cameras detected.")
        else: st.success(f"Cameras found at: {available}")

    st.markdown("---")
    st.write("📷 SELECT CAMERA SOURCE:")
    cam_type = st.radio("Choose Source:", ["Laptop (Integrated)", "USB (External)"], index=1)
    
    if cam_type == "USB (External)":
        c_usb = st.number_input("USB Camera Index", min_value=0, max_value=10, value=1, step=1)
    else:
        c_usb = 0 # Laptop is always 0
    
    st.markdown("---")
    st.caption("Note: Index 0 is typically the built-in webcam. External cameras are usually 1, 2, or 3.")

if st.session_state.active:
    caps = []
    # محاولة فتح الكاميرا المختارة
    source_label = "Laptop (Integrated)" if c_usb == 0 and cam_type == "Laptop (Integrated)" else f"USB (External) Index {c_usb}"
    st.sidebar.info(f"🔄 Initializing: {source_label}")
    
    c = cv2.VideoCapture(c_usb, cv2.CAP_DSHOW)
    if c.isOpened(): 
        caps.append(c)
        st.sidebar.success(f"✅ Active: {source_label}")
    else:
        st.sidebar.error(f"❌ Failed to open: {source_label}")
        c.release()

    if not caps:
        st.error("No Video Sources Found.")
        st.session_state.active = False
    else:
        while st.session_state.active:
            raw_data = []
            danger_ids = []
            
            for index, cap in enumerate(caps):
                ret, frame = cap.read()
                if not ret: continue
                
                # المعالجة المجمعة
                p_res = p_model.predict(frame, conf=0.4, classes=[0], verbose=False)
                combined = []
                for r in ppe_old.predict(frame, conf=0.15, verbose=False):
                    for b in r.boxes:
                        n, c = ppe_old.names[int(b.cls[0])].lower(), float(b.conf[0])
                        is_v = any(x in n for x in ["vest", "yelek", "suit"])
                        if (is_v and c>=0.55) or (not is_v and c>=0.15):
                            if n not in NEG: combined.append({"n":n, "c":-1, "b":b.xyxy[0].tolist()})
                for r in ppe_new.predict(frame, conf=0.15, verbose=False):
                    for b in r.boxes:
                        cl, c = int(b.cls[0]), float(b.conf[0])
                        if (cl==0 and c>=0.15) or (cl!=0 and c>=0.40):
                            combined.append({"n":ppe_new.names[cl].lower(), "c":cl, "b":b.xyxy[0].tolist()})

                scores = []
                for pb in p_res[0].boxes:
                    bb = pb.xyxy[0].tolist()
                    match = [it for it in combined if is_inside(bb, it["b"])]
                    tn, tc = {it["n"] for it in match}, {it["c"] for it in match}
                    s = 0
                    if (0 in tc) or bool(tn & H_NAMES): s += 50
                    if (2 in tc) or bool(tn & V_NAMES): s += 30
                    if (1 in tc) or bool(tn & S_NAMES): s += 20
                    scores.append(s)
                    clr = (0,255,0) if s==100 else (255,150,0) if s>55 else (0,255,255) if s==50 else (0,165,255) if s==30 else (0,0,255)
                    cv2.rectangle(frame, (int(bb[0]),int(bb[1])), (int(bb[2]),int(bb[3])), clr, 3)
                    cv2.putText(frame, f"SAFE:{s}%", (int(bb[0]), int(bb[1])-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, clr, 3)

                avg = sum(scores)/len(scores) if scores else 100
                if 0 in scores: danger_ids.append(index)
                raw_data.append({"img":cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), "avg":avg, "count":len(scores), "d": (0 in scores)})

            # 2. عرض الكاميرا والمؤشرات
            with display_area.container():
                main_cols = st.columns([1, 2.5])
                
                if raw_data:
                    d = raw_data[0]
                    
                    with main_cols[0]:
                        st.markdown("### 📊 Live Analytics")
                        st.markdown(f"""
                        <div style='background: #0a111a; padding: 20px; border-left: 3px solid #00C9FF; border-radius: 4px;'>
                            <h4 style='color: #64748b; margin: 0;'>CURRENT SAFETY</h4>
                            <div style='font-size: 2.5rem; color: #92FE9D; font-family: Orbitron;'>{int(d['avg'])}%</div>
                            <hr style='border: 0; border-top: 1px solid #1e3a5f; margin: 15px 0;'>
                            <h4 style='color: #64748b; margin: 0;'>WORKERS IN FRAME</h4>
                            <div style='font-size: 2.5rem; color: #00C9FF; font-family: Orbitron;'>{d['count']}</div>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        if d['d']:
                            st.error("⚠ CRITICAL PPE BREACH")
                    
                    with main_cols[1]:
                        # الشريط المعلوماتي فوق الكاميرا - عدد الأشخاص على اليمين
                        st.markdown(f"""
                        <div class='cam-header-strip'>
                            <span class='cam-name-tag'>LIVE MONITOR: USB CAM</span>
                            <span class='cam-stat-tag' style='margin-left: auto;'>WORKERS DETECTED: {d['count']}</span>
                        </div>
                        """, unsafe_allow_html=True)
                        st.image(d['img'], use_container_width=True)

            # 3. الشريط الإحصائي السفلي (Footer)
            gl_avg = raw_data[0]['avg'] if raw_data else 100
            gl_cnt = raw_data[0]['count'] if raw_data else 0
            
            footer_area.markdown(f"""
            <div class="footer-analytics">
                <div class="global-metric">
                    <div class="metric-item"><div class="metric-val">{int(gl_avg)}%</div><div class="metric-lbl">Facility Safety</div></div>
                    <div class="metric-item"><div class="metric-val" style="color:#00C9FF">{gl_cnt}</div><div class="metric-lbl">Total People</div></div>
                </div>
                <div style="color:{'#ff4d4d' if danger_ids else '#64748b'}; font-family:Orbitron; padding-top:10px; font-size:14px;">
                    {'⚠ BREACH DETECTED ⚠' if danger_ids else '● SYSTEM SECURE'}
                </div>
            </div>
            """, unsafe_allow_html=True)

            if danger_ids: play_alarm()
            time.sleep(0.01)

    for cap in caps: cap.release()
else:
    st.info("System Ready. Activating Monitoring Console...")