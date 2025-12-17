import numpy as np
import pandas as pd
import streamlit as st
import joblib
from tensorflow.keras.models import load_model

# =============================
# Page config
# =============================
st.set_page_config(
    page_title="Diabetes Predictor (ANN)",
    page_icon="🩺",
    layout="centered"
)

# =============================
# Styling (clean + centered)
# =============================
st.markdown("""
<style>
  .block-container { padding-top: 2.2rem; padding-bottom: 2.2rem; max-width: 920px; }

  .app-hero {
    text-align: center;
    padding: 1.6rem 1.4rem;
    border-radius: 18px;
    background: radial-gradient(circle at 10% 10%, rgba(59,130,246,.18), transparent 55%),
                radial-gradient(circle at 90% 30%, rgba(16,185,129,.18), transparent 55%),
                rgba(255,255,255,.02);
    border: 1px solid rgba(148,163,184,.28);
  }
  .app-hero h1 { margin: 0; line-height: 1.15; }
  .app-hero p { margin: .45rem 0 0 0; opacity: .85; font-size: 1rem; }

  .card {
    padding: 1.1rem 1.1rem;
    border-radius: 18px;
    border: 1px solid rgba(148,163,184,.28);
    background: rgba(255,255,255,.02);
  }

  /* Number inputs */
  div[data-baseweb="input"] input {
    border-radius: 12px !important;
  }

  /* Primary button full width */
  div.stButton > button {
    width: 100%;
    border-radius: 14px;
    height: 46px;
    font-weight: 800;
    border: 1px solid rgba(59,130,246,.55);
    background: linear-gradient(135deg, rgba(59,130,246,.95), rgba(16,185,129,.85));
    color: white;
  }
  div.stButton > button:hover {
    filter: brightness(1.05);
    border: 1px solid rgba(59,130,246,.75);
  }

  .muted { opacity: .85; }
</style>
""", unsafe_allow_html=True)

# =============================
# Load artifacts
# =============================
@st.cache_resource
def load_artifacts():
    imputer = joblib.load("imputer.joblib")
    scaler = joblib.load("scaler.joblib")
    model = load_model("model_diabetes.h5")  # kalau kamu pakai .keras, ganti nama file di sini
    return imputer, scaler, model

try:
    imputer, scaler, model = load_artifacts()
except Exception as e:
    st.error("Gagal load file model/preprocessor. Pastikan file ini ada di folder yang sama dengan app.py:")
    st.code("model_diabetes.h5\nimputer.joblib\nscaler.joblib")
    st.exception(e)
    st.stop()

# =============================
# Header (center)
# =============================
st.markdown("""
<div class="app-hero">
  <h1>🩺 Diabetes Predictor (ANN)</h1>
  <p>Masukkan data pasien, lalu model ANN akan memprediksi risiko diabetes (0/1).</p>
</div>
""", unsafe_allow_html=True)

st.write("")

# =============================
# Input form
# =============================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Input Data Pasien")

c1, c2 = st.columns(2)

with c1:
    Pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1, step=1)
    Glucose = st.number_input("Glucose", min_value=0, max_value=300, value=120, step=1)
    BloodPressure = st.number_input("BloodPressure", min_value=0, max_value=200, value=70, step=1)
    SkinThickness = st.number_input("SkinThickness", min_value=0, max_value=100, value=20, step=1)

with c2:
    Insulin = st.number_input("Insulin", min_value=0, max_value=900, value=80, step=1)
    BMI = st.number_input("BMI", min_value=0.0, max_value=80.0, value=28.0, step=0.1, format="%.1f")
    DiabetesPedigreeFunction = st.number_input("DiabetesPedigreeFunction", min_value=0.0, max_value=3.0, value=0.5, step=0.01, format="%.2f")
    Age = st.number_input("Age", min_value=1, max_value=120, value=30, step=1)

st.markdown("</div>", unsafe_allow_html=True)

st.write("")

# =============================
# Prepare input
# =============================
input_df = pd.DataFrame([{
    "Pregnancies": Pregnancies,
    "Glucose": Glucose,
    "BloodPressure": BloodPressure,
    "SkinThickness": SkinThickness,
    "Insulin": Insulin,
    "BMI": BMI,
    "DiabetesPedigreeFunction": DiabetesPedigreeFunction,
    "Age": Age
}])

# Apply same "0 as missing" logic
cols_zero_as_missing = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
input_df[cols_zero_as_missing] = input_df[cols_zero_as_missing].replace(0, np.nan)

# =============================
# Predict
# =============================
do_predict = st.button("Prediksi", use_container_width=True)

if do_predict:
    x_imp = imputer.transform(input_df)
    x_scl = scaler.transform(x_imp)

    prob = float(model.predict(x_scl, verbose=0).ravel()[0])   # P(diabetes=1)
    pred = 1 if prob >= 0.5 else 0

    prob_no = 1 - prob

    label = "DIABETES" if pred == 1 else "TIDAK DIABETES"
    color = "#ef4444" if pred == 1 else "#22c55e"

    st.write("")
    st.markdown("""
    <div style="text-align:center; padding: 1.5rem; border-radius: 18px;
                border:1px solid rgba(148,163,184,.28);
                background: rgba(255,255,255,.02);">
        <h2>Hasil Prediksi</h2>
        <h1 style="color:{}; margin: .25rem 0;">{}</h1>
        <p style="font-size:1.05rem; margin: .5rem 0;">
            Berdasarkan model Artificial Neural Network (ANN),
            pasien diprediksi <b>{}</b>.
        </p>
        <p class="muted" style="margin: .2rem 0;">
            Tingkat risiko diabetes: <b>{:.1f}%</b>
        </p>
    </div>
    """.format(
        color,
        label,
        "mengalami diabetes" if pred == 1 else "tidak mengalami diabetes",
        prob * 100
    ), unsafe_allow_html=True)

    st.write("")

    # =========================
    # Grafik Probabilitas
    # =========================
    st.subheader("Visualisasi Probabilitas Klasifikasi")

    chart_df = pd.DataFrame({
        "Kelas": ["Tidak Diabetes", "Diabetes"],
        "Probabilitas": [prob_no, prob]
    }).set_index("Kelas")

    st.bar_chart(chart_df)

st.write("")
st.caption("TA-11 ANN | Streamlit Deployment")
