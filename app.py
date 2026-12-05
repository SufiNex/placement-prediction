import streamlit as st
import pickle
import numpy as np

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Placement AI | Student Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

* {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0B1120;
    color: #F1F5F9;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1250px;
    padding: 2rem 3rem 3rem 3rem;
}

[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid #263449;
}

[data-testid="stSidebar"] .block-container {
    padding: 2rem 1rem;
}

.brand {
    font-size: 23px;
    font-weight: 800;
    color: #60A5FA;
    margin-bottom: 5px;
}

.brand-sub {
    color: #94A3B8;
    font-size: 12px;
    margin-bottom: 30px;
}

.page-heading {
    font-size: 32px;
    font-weight: 800;
    color: #F8FAFC;
    margin-bottom: 5px;
}

.page-subtitle {
    color: #94A3B8;
    font-size: 14px;
    margin-bottom: 30px;
}

.hero {
    background: linear-gradient(120deg, #172554, #12304A);
    border: 1px solid #29466E;
    padding: 35px;
    border-radius: 20px;
    margin-bottom: 30px;
}

.hero h1 {
    color: #FFFFFF;
    font-size: 36px;
    font-weight: 800;
    margin: 0;
}

.hero p {
    color: #CBD5E1;
    font-size: 15px;
    line-height: 1.8;
}

.hero-tag {
    display: inline-block;
    background: #1E40AF;
    color: #DBEAFE;
    padding: 7px 13px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 700;
    margin-bottom: 18px;
}

.section-heading {
    font-size: 21px;
    font-weight: 700;
    color: #F1F5F9;
    margin-bottom: 15px;
}

.stat-card {
    background: #151F32;
    border: 1px solid #263449;
    border-radius: 15px;
    padding: 22px;
    min-height: 125px;
}

.stat-icon {
    font-size: 23px;
    margin-bottom: 12px;
}

.stat-label {
    color: #94A3B8;
    font-size: 12px;
    margin-bottom: 7px;
}

.stat-value {
    color: #F8FAFC;
    font-size: 17px;
    font-weight: 700;
}

.panel {
    background: #151F32;
    border: 1px solid #263449;
    border-radius: 18px;
    padding: 26px;
    margin-bottom: 20px;
}

.panel-title {
    font-size: 19px;
    font-weight: 700;
    color: #F8FAFC;
    margin-bottom: 8px;
}

.panel-desc {
    color: #94A3B8;
    font-size: 13px;
    margin-bottom: 20px;
}

.result-placed {
    background: #12352C;
    border: 1px solid #16634B;
    border-radius: 16px;
    padding: 28px;
    text-align: center;
}

.result-not-placed {
    background: #39251F;
    border: 1px solid #854D32;
    border-radius: 16px;
    padding: 28px;
    text-align: center;
}

.result-label {
    font-size: 12px;
    color: #CBD5E1;
    letter-spacing: 2px;
}

.result-value {
    font-size: 32px;
    font-weight: 800;
    color: #FFFFFF;
    margin: 10px 0;
}

.footer {
    text-align: center;
    color: #64748B;
    font-size: 12px;
    padding: 25px 0;
    border-top: 1px solid #263449;
    margin-top: 40px;
}

div.stButton > button {
    width: 100%;
    height: 48px;
    border-radius: 10px;
    font-weight: 600;
    border: 1px solid #3B82F6;
    transition: 0.2s;
}

div.stButton > button[kind="primary"] {
    background: #2563EB;
    color: white;
}

div.stButton > button[kind="primary"]:hover {
    background: #1D4ED8;
    border-color: #60A5FA;
}

div[data-testid="stNumberInput"] input {
    background: #151F32;
    color: white;
    border-radius: 9px;
}

div[data-testid="stExpander"] {
    background: #151F32;
    border: 1px solid #263449;
    border-radius: 12px;
}

div[data-testid="stMetric"] {
    background: #151F32;
    border: 1px solid #263449;
    padding: 20px;
    border-radius: 13px;
}

label, p, h1, h2, h3 {
    color: inherit;
}

@media (max-width: 768px) {
    .block-container {
        padding: 1.2rem 1rem;
    }

    .hero {
        padding: 23px;
    }

    .hero h1 {
        font-size: 27px;
    }

    .page-heading {
        font-size: 25px;
    }
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    return model, scaler

try:
    model, scaler = load_model()
except Exception as e:
    st.error("Unable to load model or scaler.")
    st.exception(e)
    st.stop()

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

    st.markdown("""
    <div class="brand">🎓 PLACEMENT AI</div>
    <div class="brand-sub">STUDENT ANALYTICS PLATFORM</div>
    """, unsafe_allow_html=True)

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

    st.markdown("##### MODEL STATUS")

    st.success("Model Loaded Successfully")

    st.markdown("""
    <div style="color:#64748B;font-size:11px;margin-top:25px;">
        VERSION 1.0.0<br>
        POWERED BY STREAMLIT
    </div>
    """, unsafe_allow_html=True)

# ---------------- DASHBOARD ----------------
if st.session_state.page == "Dashboard":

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

    st.markdown(
        '<div class="section-heading">Platform Overview</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-icon">🤖</div>
            <div class="stat-label">MACHINE LEARNING</div>
            <div class="stat-value">Logistic Regression</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-icon">⚙️</div>
            <div class="stat-label">PREPROCESSING</div>
            <div class="stat-value">StandardScaler</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-icon">📊</div>
            <div class="stat-label">INPUT FEATURES</div>
            <div class="stat-value">CGPA + IQ</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    left, right = st.columns([1.4, 1])

    with left:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">About This Application</div>
            <p style="color:#94A3B8;line-height:1.9;font-size:14px;">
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
            <div class="panel-title">How It Works</div>
            <p style="color:#CBD5E1;line-height:2.2;font-size:14px;">
                01 &nbsp; Enter student details<br>
                02 &nbsp; Scale input features<br>
                03 &nbsp; Apply ML model<br>
                04 &nbsp; View prediction result
            </p>
        </div>
        """, unsafe_allow_html=True)

    if st.button("🚀 Start Placement Prediction", type="primary"):
        st.session_state.page = "Prediction"
        st.rerun()

# ---------------- PREDICTION PAGE ----------------
elif st.session_state.page == "Prediction":

    st.markdown(
        '<div class="page-heading">Student Assessment</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="page-subtitle">Enter student information to generate a placement prediction.</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="panel">
        <div class="panel-title">📋 Student Information</div>
        <div class="panel-desc">
            Provide the following details to analyze the student profile.
        </div>
    """, unsafe_allow_html=True)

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

    st.markdown("</div>", unsafe_allow_html=True)

    predict_col, reset_col = st.columns(2)

    with predict_col:
        predict_button = st.button(
            "🚀 Generate Prediction",
            type="primary"
        )

    with reset_col:
        reset_button = st.button("↻ Reset Form")

    if reset_button:
        st.session_state.prediction = None
        st.session_state.last_cgpa = None
        st.session_state.last_iq = None
        st.rerun()

    if predict_button:

        input_data = np.array([[cgpa, iq]], dtype=float)
        input_scaled = scaler.transform(input_data)

        st.session_state.prediction = int(
            model.predict(input_scaled)[0]
        )

        st.session_state.last_cgpa = cgpa
        st.session_state.last_iq = iq

    if st.session_state.prediction is not None:

        st.write("")

        st.markdown(
            '<div class="section-heading">Prediction Result</div>',
            unsafe_allow_html=True
        )

        result = st.session_state.prediction

        if result == 1:
            st.markdown("""
            <div class="result-placed">
                <div class="result-label">PREDICTED STATUS</div>
                <div class="result-value">✓ PLACED</div>
                <p style="color:#BBF7D0;">
                    The model predicts that this student is likely to be placed.
                </p>
            </div>
            """, unsafe_allow_html=True)

        else:
            st.markdown("""
            <div class="result-not-placed">
                <div class="result-label">PREDICTED STATUS</div>
                <div class="result-value">NOT PLACED</div>
                <p style="color:#FED7AA;">
                    The model predicts that this student is likely not to be placed.
                </p>
            </div>
            """, unsafe_allow_html=True)

        st.write("")

        r1, r2 = st.columns(2)

        with r1:
            st.metric("Student CGPA", st.session_state.last_cgpa)

        with r2:
            st.metric("Student IQ", st.session_state.last_iq)

        st.caption(
            "This is an educational estimate, not a guarantee of actual placement."
        )

# ---------------- ABOUT MODEL PAGE ----------------
elif st.session_state.page == "About Model":

    st.markdown(
        '<div class="page-heading">About The Model</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="page-subtitle">Learn about the technology behind Placement AI.</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="panel">
        <div class="panel-title">🤖 Logistic Regression</div>
        <p style="color:#94A3B8;line-height:1.8;">
            Logistic Regression is a supervised Machine Learning
            classification algorithm used to predict categorical
            outcomes. In this project, it predicts whether a student
            is likely to be placed or not placed.
        </p>
    </div>

    <div class="panel">
        <div class="panel-title">⚙️ StandardScaler</div>
        <p style="color:#94A3B8;line-height:1.8;">
            StandardScaler is used to standardize the input features
            before passing them to the trained Machine Learning model.
        </p>
    </div>

    <div class="panel">
        <div class="panel-title">📊 Model Information</div>
        <p style="color:#CBD5E1;line-height:2;">
            Algorithm: Logistic Regression<br>
            Input Features: CGPA and IQ<br>
            Preprocessing: StandardScaler<br>
            Output Classes: Placed (1), Not Placed (0)<br>
            Model File: model.pkl<br>
            Scaler File: scaler.pkl
        </p>
    </div>

    <div class="panel">
        <div class="panel-title">🛠️ Technology Stack</div>
        <p style="color:#CBD5E1;line-height:2;">
            Python · NumPy · Pandas · Scikit-learn · Streamlit
        </p>
    </div>
    """, unsafe_allow_html=True)

# ---------------- FOOTER ----------------
st.markdown("""
<div class="footer">
    <b style="color:#94A3B8;">PLACEMENT AI</b>
    <br>
    Built with Python, Scikit-learn and Streamlit
    <br><br>
    Educational use only. Actual placement outcomes depend
    on multiple factors beyond CGPA and IQ.
</div>
""", unsafe_allow_html=True)
