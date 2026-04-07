import json
import os
import pandas as pd
import streamlit as st

RESULTS_FILE = "outputs/live_results.json"

st.set_page_config(page_title="PPE Dashboard", layout="wide")
st.title("PPE Compliance Dashboard")

st.markdown("### Live Worker Safety Monitoring")

# قراءة نتائج الكشف من ملف JSON
if os.path.exists(RESULTS_FILE):
    with open(RESULTS_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
else:
    data = []

# تحويل البيانات إلى DataFrame
df = pd.DataFrame(data)

if df.empty:
    st.info("No detections yet. Start the camera script first.")
else:
    # إجمالي عدد الأشخاص، الملتزمين وغير الملتزمين، والمتوسط
    total_people = len(df)
    compliant_count = len(df[df["score"] == 100])
    non_compliant_count = len(df[df["score"] < 100])
    avg_score = round(df["score"].mean(), 2)

    # حساب نسبة الالتزام في المكان بناءً على الأشخاص المتواجدين
    overall_compliance_percentage = (compliant_count / total_people) * 100 if total_people > 0 else 0

    # عرض نسبة الالتزام في المكان
    st.markdown(f"### Overall Compliance: {overall_compliance_percentage:.2f}%")

    # عرض المؤشرات في الأعمدة
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total People", total_people)
    c2.metric("Compliant", compliant_count)
    c3.metric("Non-Compliant", non_compliant_count)
    c4.metric("Average Score", avg_score)

    # عرض البيانات في الجدول
    st.markdown("### Current Status Table")
    df["Status"] = df["score"].apply(lambda x: "Compliant" if x == 100 else "Non-Compliant")
    df["Color"] = df["score"].apply(lambda x: "green" if x == 100 else "yellow" if x >= 65 else "orange" if x >= 35 else "red")
    st.dataframe(df.style.apply(lambda x: ["background-color: green" if c == "green" else 
                                            "background-color: yellow" if c == "yellow" else
                                            "background-color: orange" if c == "orange" else 
                                            "background-color: red" for c in x], axis=1))
    
    # التنبيهات
    st.markdown("### Alerts")
    if non_compliant_count > 0:
        st.warning(f"There are {non_compliant_count} non-compliant people right now.")
        bad_df = df[df["score"] < 100][["person_id", "score", "missing_items", "alert"]]
        st.dataframe(bad_df, use_container_width=True)
    else:
        st.success("All detected people are compliant.")