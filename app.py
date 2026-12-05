import streamlit as st
import pickle
import numpy as np
from pathlib import Path

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="Placement AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# THEME
# ==================================================

if "theme" not in st.session_state:
    st.session_state.theme = "Light"

theme = st.session_state.theme

if theme == "Light":
    bg = "#F6F8FC"
    card = "#FFFFFF"
    sidebar = "#FFFFFF"
    text = "#172033"
    muted = "#718096"
    border = "#E5EAF2"
    primary = "#4263EB"
    soft = "#EEF2FF"
else:
    bg = "#101827"
    card = "#1B293B"
    sidebar = "#151F30"
    text = "#F1F5F9"
    muted = "#A0AEC0"
    border = "#2D3B50"
    primary = "#7897FF"
    soft = "#243653"

# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif;
}}

.stApp {{
    background: {bg};
    color: {text};
}}

[data-testid="stSidebar"] {{
    background: {sidebar};
    border-right: 1px solid {border};
}}

.block-container {{
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}}

h1, h2, h3, h4, p, label {{
    color: {text} !important;
}}

.brand {{
    font-size: 23px;
    font-weight: 800;
    color: {primary};
    margin: 10px 0 3px;
}}

.muted {{
    color: {muted} !important;
    font-size: 13px;
}}

.hero {{
    background: linear-gradient(120deg, {card}, {soft});
    border: 1px solid {border};
    border-radius: 20px;
    padding: 32px;
    margin-bottom: 25px;
}}

.hero-tag {{
    color: {primary};
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.5px;
}}

.hero h1 {{
    font-size: 34px;
    font-weight: 800;
    margin: 12px 0;
}}

.hero p {{
    color: {muted} !important;
    font-size: 14px;
    line-height: 1.8;
    max-width: 700px;
}}

.card {{
    background: {card};
    border: 1px solid {border};
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 18px;
    box-shadow: 0 4px 18px rgba(20,40,80,0.04);
}}

.metric-label {{
    color: {muted};
    font-size: 13px;
}}

.metric-value {{
    color: {text};
    font-size: 25px;
    font-weight: 800;
    margin-top: 8px;
}}

.metric-icon {{
    font-size: 23px;
    margin-bottom: 10px;
}}

.result {{
    background: {card};
    border: 1px solid {border};
    border-radius: 18px;
    padding: 30px;
    text-align: center;
    margin-top: 20px;
}}

.result-icon {{
    font-size: 42px;
}}

.result h2 {{
    font-size: 27px;
    margin: 12px 0;
}}

.result p {{
    color: {muted} !important;
    font-size: 14px;
}}

.section-title {{
    font-size: 21px;
    font-weight: 700;
    margin: 25px 0 5px;
}}

div.stButton > button,
div[data-testid="stFormSubmitButton"] button {{
    background: {primary};
    color: white !important;
    border: none;
    border-radius: 10px;
    min-height: 45px;
    font-weight: 600;
}}

div.stButton > button:hover {{
    opacity: 0.88;
    border: none;
}}

.footer {{
    border-top: 1px solid {border};
    padding-top: 18px;
    margin-top: 40px;
    text-align: center;
    color: {muted};
    font-size: 12px;
}}

@media(max-width: 768px) {{
    .hero {{ padding: 22px; }}
    .hero h1 {{ font-size: 26px; }}
    .block-container {{ padding: 1rem; }}
}}
</style>
""", unsafe_allow_html=True)

# ==================================================
# LOAD MODEL
# ==================================================

BASE_DIR = Path(__file__).parent

@st.cache_resource
def load_models():
    with open(BASE_DIR / "model.pkl", "rb") as f:
        model = pickle.load(f)

    with open(BASE_DIR / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    return model, scaler

try:
    model, scaler = load_models()
    model_loaded = True
except Exception as e:
    model_loaded = False
    model_error = str(e)

# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:
    st.markdown(
        '<div class="brand">🎓 Placement AI</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<p class="muted">Student Career Analytics</p>',
        unsafe_allow_html=True
    )

    st.divider()

    page = st.radio(
        "NAVIGATION",
        ["Dashboard", "Predict Placement", "About"],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("**Appearance**")

    new_theme = st.selectbox(
        "Select Theme",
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

    st.caption("Built with Python & Streamlit")

###############REUSABLE FUNCTIONS##################

def hero(tag, title, description):
    st.markdown(f"""
    <div class="hero">
        <div class="hero-tag">{tag}</div>
        <h1>{title}</h1>
        <p>{description}</p>
    </div>
    """, unsafe_allow_html=True)


def metric(icon, label, value):
    st.markdown(f"""
    <div class="card">
        <div class="metric-icon">{icon}</div>
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)

def footer():
    st.markdown("""
    <div class="footer">
        Placement AI · Student Placement Prediction System
        <br>
        Developed using Python, Machine Learning & Streamlit
    </div>
    """, unsafe_allow_html=True)

###################DASHBOARD#######################

if page == "Dashboard":

    hero(
        "STUDENT ANALYTICS PLATFORM",
        "Welcome to Placement AI",
        "An intelligent machine learning application that "
        "estimates student placement outcomes using academic "
        "performance indicators."
    )

    st.markdown(
        '<div class="section-title">Platform Overview</div>',
        unsafe_allow_html=True
    )
    st.caption("A quick look at the application.")

    c1, c2, c3 = st.columns(3)

    with c1:
        metric("📊", "Input Features", "02")

    with c2:
        metric("🤖", "ML Algorithm", "Logistic Regression")

    with c3:
        metric("⚡", "Prediction", "Instant")

    left, right = st.columns(2)

    with left:
        st.markdown("""
        <div class="card">
            <h3>About Placement AI</h3>
            <p class="muted">
                This application predicts student placement
                outcomes using CGPA and IQ score.
            </p>
            <br>
            <h4>Key Features</h4>
            <p class="muted">
                • Student information input<br><br>
                • Machine learning prediction<br><br>
                • Instant placement result<br><br>
                • Simple and user-friendly interface
            </p>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.markdown("""
        <div class="card">
            <h3>How It Works</h3>
            <p class="muted">
                <b>01 · Input</b><br>
                Enter CGPA and IQ score.
                <br><br>
                <b>02 · Processing</b><br>
                StandardScaler transforms the input.
                <br><br>
                <b>03 · Prediction</b><br>
                Logistic Regression processes the data.
                <br><br>
                <b>04 · Result</b><br>
                View the predicted placement status.
            </p>
        </div>
        """, unsafe_allow_html=True)

    footer()

#############PREDICTION####################

elif page == "Predict Placement":

    hero(
        "MACHINE LEARNING",
        "Student Placement Predictor",
        "Enter student details below to generate an estimated "
        "placement prediction."
    )

    st.markdown(
        '<div class="section-title">Student Information</div>',
        unsafe_allow_html=True
    )
    st.caption("Enter the required academic details.")

    if not model_loaded:
        st.error("Model loading failed. Check model.pkl and scaler.pkl.")
        st.code(model_error)

    else:
        col1, col2 = st.columns([1.3, 0.7])

        with col1:
            with st.form("prediction_form"):
                st.markdown("### Academic Details")

                cgpa = st.number_input(
                    "Student CGPA",
                    min_value=3.3,
                    max_value=8.5,
                    value=6.5,
                    step=0.1
                )

                iq = st.number_input(
                    "Student IQ Score",
                    min_value=37,
                    max_value=233,
                    value=120,
                    step=1
                )

                submitted = st.form_submit_button(
                    "Generate Prediction",
                    use_container_width=True
                )

        with col2:
            st.markdown("""
            <div class="card">
                <h3>Input Guidelines</h3>
                <p class="muted">
                    <b>CGPA</b><br>
                    Student academic performance.
                    <br><br>
                    <b>IQ Score</b><br>
                    Numerical IQ score used by the model.
                </p>
            </div>
            """, unsafe_allow_html=True)

            st.info(
                "This tool provides an estimate, not a guarantee "
                "of actual placement."
            )

        if submitted:
            try:
                input_data = np.array([[cgpa, iq]], dtype=float)
                input_scaled = scaler.transform(input_data)
                prediction = model.predict(input_scaled)[0]

                st.divider()
                st.markdown("### Prediction Result")

                if prediction == 1:
                    st.markdown("""
                    <div class="result">
                        <div class="result-icon">🎉</div>
                        <h2>Placement Predicted</h2>
                        <p>
                            The model predicts a positive placement
                            outcome for this student.
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="result">
                        <div class="result-icon">📘</div>
                        <h2>Placement Not Predicted</h2>
                        <p>
                            The model predicts a negative placement
                            outcome for this student.
                        </p>
                    </div>
                    """, unsafe_allow_html=True)

                a, b = st.columns(2)

                with a:
                    metric("🎓", "Entered CGPA", f"{cgpa:.1f}")

                with b:
                    metric("🧠", "Entered IQ Score", str(iq))

            except Exception as e:
                st.error(f"Prediction error: {e}")

    footer()

##############ABOUT##################

elif page == "About":

    hero(
        "PROJECT INFORMATION",
        "About This Project",
        "Discover the technology and machine learning workflow "
        "behind the Student Placement Prediction application."
    )

    st.markdown("""
    <div class="card">
        <h3>Project Overview</h3>
        <p class="muted">
            Placement AI is a machine learning project designed
            to estimate student placement outcomes using academic
            indicators such as CGPA and IQ score.
        </p>
        <p class="muted">
            It demonstrates data preprocessing, feature scaling,
            classification and deployment through Streamlit.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Technology Stack")

    a, b, c = st.columns(3)

    with a:
        metric("🐍", "Language", "Python")

    with b:
        metric("🧠", "Algorithm", "Logistic Regression")

    with c:
        metric("🌐", "Framework", "Streamlit")

    st.markdown("### Project Workflow")

    workflow = [
        ("01", "Data Input", "Collect CGPA and IQ score."),
        ("02", "Feature Scaling", "Transform inputs with StandardScaler."),
        ("03", "Model Prediction", "Use the trained classification model."),
        ("04", "Result", "Display the predicted placement status.")
    ]

    for number, title, description in workflow:
        st.markdown(f"""
        <div class="card">
            <h4>{number} · {title}</h4>
            <p class="muted">{description}</p>
        </div>
        """, unsafe_allow_html=True)

    st.info(
        "This project is for educational purposes. "
        "Predictions are estimates and are not guaranteed outcomes."
    )

    footer()
