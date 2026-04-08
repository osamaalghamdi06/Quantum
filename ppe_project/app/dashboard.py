import json
import os
import pandas as pd
import streamlit as st
import plotly.express as px

RESULTS_FILE = "outputs/live_results.json"

# إعداد الصفحة
st.set_page_config(page_title="Safety Pro Dashboard", layout="wide", page_icon="🛡️")

# --- CSS الألوان الجديدة والتصميم المودرن ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Tajawal:wght@300;500;700&display=swap');

    * {
        font-family: 'Tajawal', sans-serif;
    }

    /* تغيير لون الخلفية العام إلى رمادي مائل للزرقة بارد ومريح */
    .stApp {
        background-color: #F0F2F6;
    }

    /* تصميم الكروت (المؤشرات) بلون أبيض ناصع وظل ناعم */
    div[data-testid="stMetric"] {
        background: white;
        border-left: 5px solid #00d2ff; /* خط جانبي جمالي */
        border-radius: 15px;
        box-shadow: 0 10px 20px rgba(0,0,0,0.05);
        padding: 20px;
    }

    /* تخصيص الهيدر (الجزء العلوي) */
    .main-header {
        background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%);
        padding: 30px;
        border-radius: 20px;
        color: white;
        margin-bottom: 30px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }

    /* تحسين شكل الجداول */
    .stDataFrame {
        border-radius: 15px;
        background-color: white;
    }
    
    /* أزرار Streamlit */
    .stButton>button {
        border-radius: 20px;
        background-color: #2a5298;
        color: white;
        border: none;
        padding: 10px 25px;
    }
    </style>
    """, unsafe_allow_html=True)

# --- الهيدر الجديد ---
st.markdown("""
    <div class="main-header">
        <h1 style='color: white; margin:0;'>المنصة الذكية لمراقبة السلامة المهنية</h1>
        <p style='opacity: 0.8;'>تحليل فوري لالتزام العاملين بمعدات الوقاية الشخصية (PPE)</p>
    </div>
    """, unsafe_allow_html=True)

# --- منطق البيانات ---
if os.path.exists(RESULTS_FILE):
    with open(RESULTS_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
else:
    data = []

df = pd.DataFrame(data)

if df.empty:
    st.info("🔄 في انتظار استقبال البيانات من نظام الرصد...")
else:
    # الحسابات
    total = len(df)
    compliant = len(df[df["score"] == 100])
    non_compliant = total - compliant
    avg_score = df["score"].mean()

    # المؤشرات العلوية بألوان مريحة
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("إجمالي الحضور", total)
    with c2:
        st.metric("الملتزمين", compliant, f"{(compliant/total)*100:.0f}%")
    with c3:
        st.metric("غير الملتزمين", non_compliant, f"-{non_compliant}", delta_color="inverse")
    with c4:
        st.metric("جودة الالتزام", f"{avg_score:.1f}%")

    st.write("##")

    # تقسيم العرض
    left_col, right_col = st.columns([1, 1])

    with left_col:
        st.subheader("📊 ملخص الحالة العامة")
        # رسم بياني بألوان مريحة (أزرق وأخضر)
        fig = px.pie(
            names=['آمن (Safe)', 'في خطر (Risk)'], 
            values=[compliant, non_compliant],
            color_discrete_sequence=['#00b894', '#ff7675'],
            hole=0.6
        )
        fig.update_layout(showlegend=True, margin=dict(t=0, b=0, l=0, r=0))
        st.plotly_chart(fig, use_container_width=True)

    with right_col:
        st.subheader("🚨 قائمة التنبيهات العاجلة")
        if non_compliant > 0:
            for idx, row in df[df["score"] < 100].iterrows():
                st.markdown(f"""
                <div style="background-color: #fff5f5; padding: 15px; border-radius: 10px; border-right: 5px solid #ff7675; margin-bottom: 10px;">
                    <strong style="color: #d63031;">فرد رقم {row['person_id']}</strong><br>
                    <small style="color: #636e72;">النواقص: {row['missing_items']}</small>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.success("جميع العاملين في الموقع ملتزمون بإجراءات السلامة.")

    # الجدول السفلي
    st.write("---")
    st.subheader("📝 سجل البيانات التفصيلي")
    
    # تنسيق الجدول
    def style_df(v):
        if v == 100: return 'color: #00b894; font-weight: bold;'
        elif v >= 70: return 'color: #fdcb6e; font-weight: bold;'
        else: return 'color: #d63031; font-weight: bold;'

    st.dataframe(df.style.applymap(style_df, subset=['score']), use_container_width=True)

# فوتر بسيط
st.markdown("<br><hr><center style='color: #636e72;'>نظام SafeGuard AI v3.0 | 2026</center>", unsafe_allow_html=True)