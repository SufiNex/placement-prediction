import streamlit as st
import pickle
import numpy as np
from pathlib import Path

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Placement AI | Student Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).parent

# ---------------- THEME ----------------

if "theme" not in st.session_state:
    st.session_state.theme = "Light"

theme = st.session_state.theme

if theme == "Light":
    bg, sidebar, card = "#F6F8FC", "#FFFFFF", "#FFFFFF"
    text, muted = "#172033", "#718096"
    border, primary, soft = "#E5EAF2", "#4263EB", "#EEF2FF"
else:
    bg, sidebar, card = "#0B1120", "#111827", "#151F32"
    text, muted = "#F1F5F9", "#94A3B8"
    border, primary, soft = "#263449", "#60A5FA", "#172554"

# ---------------- CUSTOM CSS ----------------

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

* {{ font-family: 'Inter', sans-serif; }}

.stApp {{ background: {bg}; color: {text}; }}

[data-testid="stSidebar"] {{
    background: {sidebar};
    border-right: 1px solid {border};
}}

.block-container {{
    max-width: 1200px;
    padding: 2rem 2.5rem;
}}

h1, h2, h3, h4, p, label {{
    color: {text} !important;
}}

.brand {{
    color: {primary};
    font-size: 23px;
    font-weight: 800;
}}

.muted {{ color: {muted} !important; font-size: 13px; }}

.hero {{
    background: linear-gradient(120deg, {card}, {soft});
    border: 1px solid {border};
    border-radius: 18px;
    padding: 28px;
    min-height: 230px;
}}

.hero-tag {{
    color: {primary};
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.3px;
}}

.hero h1 {{
    font-size: 30px;
    font-weight: 800;
    margin: 15px 0 10px;
}}

.hero p {{
    color: {muted} !important;
    font-size: 14px;
    line-height: 1.8;
}}

.hero-image img {{
    width: 100%;
    height: 230px;
    object-fit: cover;
    object-position: center;
    border-radius: 16px;
    border: 1px solid {border};
}}

.section-heading {{
    font-size: 21px;
    font-weight: 700;
    margin: 25px 0 12px;
}}

.panel, .stat-card {{
    background: {card};
    border: 1px solid {border};
    border-radius: 15px;
    padding: 22px;
    margin-bottom: 18px;
}}

.stat-icon {{ font-size: 23px; }}
.stat-label {{ color: {muted}; font-size: 12px; margin-top: 10px; }}
.stat-value {{ color: {text}; font-size: 17px; font-weight: 700; margin-top: 7px; }}

.result {{
    background: {card};
    border: 1px solid {border};
    border-radius: 17px;
    padding: 28px;
    text-align: center;
    margin: 20px 0;
}}

.result h2 {{ font-size: 28px; }}
.result-icon {{ font-size: 40px; }}

.footer {{
    border-top: 1px solid {border};
    padding: 22px 0;
    margin-top: 40px;
    text-align: center;
    color: {muted};
    font-size: 12px;
}}

div.stButton > button,
div[data-testid="stFormSubmitButton"] button {{
    background: {primary};
    color: white !important;
    border: none;
    border-radius: 9px;
    min-height: 45px;
    font-weight: 600;
}}

div.stButton > button:hover {{
    opacity: 0.88;
    border: none;
}}

div[data-testid="stNumberInput"] input {{
    border-radius: 9px;
}}

@media(max-width: 768px) {{
    .block-container {{ padding: 1rem; }}
    .hero {{ padding: 20px; }}
    .hero h1 {{ font-size: 25px; }}
}}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    with open(BASE_DIR / "model.pkl", "rb") as f:
        model = pickle.load(f)

    with open(BASE_DIR / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    return model, scaler

try:
    model, scaler = load_model()
    model_loaded = True
    model_error = None
except Exception as e:
    model_loaded = False
    model_error = str(e)

# ---------------- SESSION STATE ----------------

if "page" not in st.session_state:
    st.session_state.page = "Dashboard"

if "prediction" not in st.session_state:
    st.session_state.prediction = None

if "last_cgpa" not in st.session_state:
    st.session_state.last_cgpa = None

if "last_iq" not in st.session_state:
    st.session_state.last_iq = None

# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown(
        '<div class="brand">🎓 PLACEMENT AI</div>',
        unsafe_allow_html=True
    )
    st.caption("STUDENT ANALYTICS PLATFORM")
    st.divider()

    st.markdown("##### MAIN MENU")

    if st.button("🏠  Dashboard", use_container_width=True):
        st.session_state.page = "Dashboard"
        st.rerun()

    if st.button("🧠  Prediction", use_container_width=True):
        st.session_state.page = "Prediction"
        st.rerun()

    if st.button("ℹ️  About Model", use_container_width=True):
        st.session_state.page = "About Model"
        st.rerun()

    st.divider()
    st.markdown("##### APPEARANCE")

    new_theme = st.selectbox(
        "Choose Theme",
        ["Light", "Dark"],
        index=0 if theme == "Light" else 1
    )

    if new_theme != theme:
        st.session_state.theme = new_theme
        st.rerun()

    st.divider()

    if model_loaded:
        st.success("Model Connected")
    else:
        st.error("Model Not Available")

    st.caption("Version 1.0.0 · Streamlit")

# ---------------- REUSABLE FUNCTIONS ----------------

def metric(icon, label, value):
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-icon">{icon}</div>
        <div class="stat-label">{label}</div>
        <div class="stat-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


def footer():
    st.markdown("""
    <div class="footer">
        <b>PLACEMENT AI</b><br>
        Built with Python, Scikit-learn and Streamlit<br><br>
        Educational use only.
    </div>
    """, unsafe_allow_html=True)

# ---------------- DASHBOARD ----------------

if st.session_state.page == "Dashboard":

    left, right = st.columns([1.6, 1], gap="large")

    with left:
        st.markdown("""
        <div class="hero">
            <div class="hero-tag">✦ MACHINE LEARNING APPLICATION</div>
            <h1>Student Placement Prediction</h1>
            <p>
                Welcome to Placement AI. Analyze student academic
                information and generate intelligent placement
                predictions using Machine Learning.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with right:
        image_path = BASE_DIR / "graduation.webp"
        if image_path.exists():
            st.image(
                str(image_path),
                use_container_width=True
            )
        else:
            st.info("Upload graduation.webp to show the graduation photo.")

    st.markdown(
        '<div class="section-heading">Platform Overview</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        metric("🤖", "MACHINE LEARNING", "Logistic Regression")

    with c2:
        metric("⚙️", "PREPROCESSING", "StandardScaler")

    with c3:
        metric("📊", "INPUT FEATURES", "CGPA + IQ")

    left, right = st.columns([1.3, 1])

    with left:
        st.markdown("""
        <div class="panel">
            <h3>About This Application</h3>
            <p class="muted">
                Placement AI is an educational Machine Learning
                application that estimates student placement
                outcomes based on academic performance and IQ.
                <br><br>
                The application uses a trained Logistic Regression
                model with StandardScaler preprocessing.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.markdown("""
        <div class="panel">
            <h3>How It Works</h3>
            <p class="muted">
                01 · Enter student details<br><br>
                02 · Scale input features<br><br>
                03 · Apply ML model<br><br>
                04 · View prediction result
            </p>
        </div>
        """, unsafe_allow_html=True)

    if st.button("🚀 Start Placement Prediction", type="primary"):
        st.session_state.page = "Prediction"
        st.rerun()

    footer()

# ---------------- PREDICTION PAGE ----------------

elif st.session_state.page == "Prediction":

    st.markdown("# Student Assessment")
    st.caption("Enter student information to generate a placement prediction.")

    if not model_loaded:
        st.error("Unable to load model or scaler.")
        st.code(model_error)

    else:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("### 📋 Student Information")

        with st.form("prediction_form"):

            cgpa_col, iq_col = st.columns(2)

            with cgpa_col:
                cgpa = st.number_input(
                    "📚 Student CGPA",
                    min_value=3.3,
                    max_value=8.5,
                    value=6.5,
                    step=0.1,
                    format="%.1f"
                )

            with iq_col:
                iq = st.number_input(
                    "🧠 Student IQ",
                    min_value=37,
                    max_value=233,
                    value=120,
                    step=1
                )

            predict_button = st.form_submit_button(
                "🚀 Generate Prediction",
                use_container_width=True
            )

        st.markdown('</div>', unsafe_allow_html=True)

        if predict_button:
            try:
                input_data = np.array([[cgpa, iq]], dtype=float)
                input_scaled = scaler.transform(input_data)

                st.session_state.prediction = int(
                    model.predict(input_scaled)[0]
                )
                st.session_state.last_cgpa = cgpa
                st.session_state.last_iq = iq

            except Exception as e:
                st.error(f"Prediction error: {e}")

        if st.session_state.prediction is not None:

            st.markdown("### Prediction Result")

            if st.session_state.prediction == 1:
                st.markdown("""
                <div class="result">
                    <div class="result-icon">🎉</div>
                    <h2>✓ PLACED</h2>
                    <p class="muted">
                        The model predicts a positive placement outcome.
                    </p>
                </div>
                """, unsafe_allow_html=True)

            else:
                st.markdown("""
                <div class="result">
                    <div class="result-icon">📘</div>
                    <h2>NOT PLACED</h2>
                    <p class="muted">
                        The model predicts a negative placement outcome.
                    </p>
                </div>
                """, unsafe_allow_html=True)

            a, b = st.columns(2)

            with a:
                st.metric("Student CGPA", st.session_state.last_cgpa)

            with b:
                st.metric("Student IQ", st.session_state.last_iq)

            st.caption("This is an educational estimate, not a guarantee of actual placement.")

            if st.button("↻ Reset Prediction"):
                st.session_state.prediction = None
                st.session_state.last_cgpa = None
                st.session_state.last_iq = None
                st.rerun()

    footer()

# ---------------- ABOUT MODEL ----------------

elif st.session_state.page == "About Model":

    st.markdown("# About The Model")
    st.caption("Learn about the technology behind Placement AI.")

    st.markdown("""
    <div class="panel">
        <h3>🤖 Logistic Regression</h3>
        <p class="muted">
            Logistic Regression is a supervised Machine Learning
            classification algorithm used to predict categorical
            outcomes. This project predicts whether a student is
            likely to be placed or not placed.
        </p>
    </div>

    <div class="panel">
        <h3>⚙️ StandardScaler</h3>
        <p class="muted">
            StandardScaler standardizes the input features before
            passing them to the trained Machine Learning model.
        </p>
    </div>

    <div class="panel">
        <h3>📊 Model Information</h3>
        <p class="muted">
            Algorithm: Logistic Regression<br>
            Input Features: CGPA and IQ<br>
            Preprocessing: StandardScaler<br>
            Output: Placed (1), Not Placed (0)<br>
            Model File: model.pkl<br>
            Scaler File: scaler.pkl
        </p>
    </div>

    <div class="panel">
        <h3>🛠️ Technology Stack</h3>
        <p class="muted">
            Python · NumPy · Pandas · Scikit-learn · Streamlit
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.info(
        "Actual placement outcomes depend on multiple factors "
        "beyond CGPA and IQ."
    )

    footer()
