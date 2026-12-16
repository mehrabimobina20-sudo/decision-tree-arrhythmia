import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
bundle = joblib.load(ROOT / "models" / "decision_tree.joblib")
model = bundle["model"]
features = bundle["features"]
medians = bundle["medians"]
metrics = json.loads((ROOT / "models" / "metrics.json").read_text(encoding="utf-8"))

st.set_page_config(page_title="پیش‌بینی آریتمی قلبی", page_icon="❤️", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;700;800&display=swap');
html, body, [class*="css"] {font-family: 'Vazirmatn', sans-serif;}
.block-container {padding-top: 2rem; max-width: 1150px;}
.hero {padding: 1.4rem 1.6rem; border-radius: 18px; background: linear-gradient(120deg,#102a43,#176b87); color: white; margin-bottom: 1rem;}
.hero h1 {font-size: 2rem; margin:0 0 .4rem 0;}
.hero p {margin:0; opacity:.9;}
.notice {padding: 1rem; border-radius: 12px; background:#fff4df; color:#684b16; border:1px solid #f3d28b;}
.result {padding:1.2rem; border-radius:14px; background:#eef6ff; border:1px solid #c9def6;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero" dir="rtl">
<h1>سامانه هوشمند پیش‌بینی آریتمی قلبی</h1>
<p>پروژه آموزشی یادگیری ماشین | الگوریتم درخت تصمیم (Decision Tree)</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="notice" dir="rtl">
<b>توضیح علمی مهم:</b> برچسب موجود در فایل داده، «آریتمی قلبی» (arrhythmia) است؛
این سامانه آریتمی را پیش‌بینی می‌کند و برای تشخیص یا پیش‌بینی حمله قلبی طراحی نشده است.
این ابزار صرفاً آموزشی و پژوهشی است و نباید مبنای تصمیم پزشکی یا جایگزین نظر پزشک قرار گیرد.
</div>
""", unsafe_allow_html=True)

tab_predict, tab_model, tab_about = st.tabs(["🔎 پیش‌بینی بیمار", "📊 ارزیابی مدل", "ℹ️ درباره پروژه"])

with tab_predict:
    st.markdown("### اطلاعات بیمار را وارد کنید", help="مقادیر اولیه بر اساس میانه داده آموزشی قرار داده شده‌اند.")
    st.caption("واحد اندازه‌گیری ویژگی‌ها مطابق فایل داده ورودی است. در صورت نامشخص بودن مقدار، مقدار پیش‌فرض را تغییر ندهید.")
    with st.form("patient_form"):
        cols = st.columns(3)
        values = {}
        for i, feature in enumerate(features):
            with cols[i % 3]:
                val = float(medians[feature])
                values[feature] = st.number_input(
                    feature.replace("_", " "),
                    value=val,
                    format="%.3f",
                    key=f"input_{feature}"
                )
        submitted = st.form_submit_button("پیش‌بینی با درخت تصمیم", type="primary", use_container_width=True)

    if submitted:
        patient = pd.DataFrame([[values[f] for f in features]], columns=features)
        prediction = int(model.predict(patient)[0])
        probability = float(model.predict_proba(patient)[0][1])
        st.markdown("---")
        st.markdown("### نتیجه پیش‌بینی")
        if prediction == 1:
            st.error("خروجی مدل: کلاس آریتمی (۱)")
        else:
            st.success("خروجی مدل: کلاس بدون آریتمی (۰)")
        st.metric("احتمال برآوردشده توسط مدل برای کلاس آریتمی", f"{probability * 100:.1f}%")
        st.progress(probability)
        st.caption("این درصد، احتمال خروجی مدل روی این داده است و لزوماً احتمال بالینی یا ریسک واقعی بیمار نیست.")

with tab_model:
    st.markdown("### عملکرد مدل روی داده آزمونِ جدا از آموزش")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{metrics['accuracy']*100:.1f}%")
    c2.metric("Precision", f"{metrics['precision']*100:.1f}%")
    c3.metric("Recall", f"{metrics['recall']*100:.1f}%")
    c4.metric("F1-score", f"{metrics['f1']*100:.1f}%")
    c5.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
    st.markdown("#### ماتریس درهم‌ریختگی")
    cm = pd.DataFrame(metrics["confusion_matrix"],
                      index=["واقعی: بدون آریتمی", "واقعی: آریتمی"],
                      columns=["پیش‌بینی: بدون آریتمی", "پیش‌بینی: آریتمی"])
    st.dataframe(cm, use_container_width=True)
    st.markdown("#### اهمیت ویژگی‌ها")
    imp = pd.DataFrame({"ویژگی": features, "اهمیت": model.feature_importances_})
    imp = imp.sort_values("اهمیت", ascending=False)
    st.bar_chart(imp.set_index("ویژگی"))
    st.caption(f"پارامترهای منتخب مدل: {metrics['best_params']}")

with tab_about:
    st.markdown("### مشخصات مجموعه‌داده و روش")
    st.write(f"- تعداد کل رکوردها: **{metrics['rows']:,}**")
    st.write(f"- نمونه‌های دارای برچسب آریتمی: **{metrics['positive_count']:,}**")
    st.write(f"- نمونه‌های بدون آریتمی: **{metrics['negative_count']:,}**")
    st.write(f"- تعداد ویژگی‌های ورودی: **{len(features)}**")
    st.write("- ستون شناسه بیمار (`patient_id`) در آموزش مدل استفاده نشده است.")
    st.write("- داده‌ها به نسبت ۸۰٪ آموزش و ۲۰٪ آزمون تقسیم شده‌اند؛ انتخاب ابرپارامترها با اعتبارسنجی متقاطع ۵ بخشی انجام شده است.")
    st.write("- معیار انتخاب مدل در جست‌وجوی شبکه‌ای: F1-score.")
    st.write("- الگوریتم: درخت تصمیم با وزن‌دهی متوازن کلاس‌ها.")
    st.markdown("### ویژگی‌های استفاده‌شده")
    st.write(", ".join(features))

st.markdown("---")
st.caption("پروژه دانشگاهی | Machine Learning with Decision Tree")
