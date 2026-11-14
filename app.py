import streamlit as st
import pickle
import numpy as np

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Student Placement Prediction",
    page_icon="🎓",
    layout="wide"
)

# CUSTOM CSS
st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}

.main-title {
    font-size: 38px;
    font-weight: 750;
    margin-bottom: 5px;
}

.subtitle {
    color: #888888;
    font-size: 16px;
    margin-bottom: 25px;
}

div.stButton > button {
    width: 100%;
    border-radius: 10px;
    height: 48px;
    font-weight: 600;
}

div[data-testid="stMetric"] {
    background-color: rgba(128, 128, 128, 0.08);
    padding: 18px;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)

# LOAD MODEL AND SCALER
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
    st.error(str(e))
    st.stop()

# HEADER
st.markdown(
    '<div class="main-title">🎓 Student Placement Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Machine Learning Based Student Placement Prediction Application'
    '</div>',
    unsafe_allow_html=True
)

# HERO SECTION
image_col, about_col = st.columns(
    [1.1, 1],
    gap="large"
)

with image_col:

    st.image(
        "https://images.unsplash.com/photo-1523050854058-8df90110c9f1?auto=format&fit=crop&w=1200&q=85",
        width="stretch"
    )

with about_col:

    st.subheader("📌 About This Project")

    st.write(
        "This application uses Machine Learning to predict "
        "whether a student is likely to be placed based on "
        "academic performance and IQ."
    )

    st.write(
        "Enter the student's CGPA and IQ to get a placement "
        "prediction using a trained Logistic Regression model."
    )

    st.divider()

    st.markdown("**🤖 Machine Learning Model**")
    st.write("Logistic Regression")

    st.markdown("**⚙️ Data Preprocessing**")
    st.write("StandardScaler")

    st.markdown("**🛠️ Technologies Used**")
    st.write(
        "Python · NumPy · Pandas · Scikit-learn · Streamlit"
    )

    with st.expander("View Project Features"):

        st.markdown("""
        - Student placement prediction
        - CGPA and IQ as input features
        - Data scaling using StandardScaler
        - Logistic Regression classification
        - Interactive Streamlit interface
        - Placed / Not Placed prediction
        """)

# STUDENT INPUT SECTION
st.divider()

st.subheader("📝 Enter Student Details")

st.caption(
    "Enter CGPA and IQ values within the ranges represented "
    "in the project dataset."
)

cgpa_col, iq_col = st.columns(2)

with cgpa_col:

    cgpa = st.number_input(
        "📚 Enter CGPA",
        min_value=3.3,
        max_value=8.5,
        value=6.5,
        step=0.1,
        format="%.1f"
    )

with iq_col:

    iq = st.number_input(
        "🧠 Enter IQ",
        min_value=37,
        max_value=233,
        value=120,
        step=1
    )

# PREDICTION
predict_col, reset_col = st.columns(2)

with predict_col:

    predict_button = st.button(
        "🚀 Predict Placement",
        type="primary",
        use_container_width=True
    )

with reset_col:

    reset_button = st.button(
        "🔄 Reset Inputs",
        use_container_width=True
    )


if reset_button:

    st.session_state["cgpa_reset"] = True
    st.rerun()


if predict_button:

    input_data = np.array(
        [[cgpa, iq]],
        dtype=float
    )

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]

    st.divider()

    st.subheader("📊 Prediction Result")

    result_col1, result_col2 = st.columns([1, 2])

    with result_col1:

        if prediction == 1:

            st.metric(
                label="Predicted Status",
                value="Placed 🎉"
            )

        else:

            st.metric(
                label="Predicted Status",
                value="Not Placed"
            )

    with result_col2:

        if prediction == 1:

            st.success(
                "The model predicts that the student is likely to be placed."
            )

        else:

            st.warning(
                "The model predicts that the student is likely not to be placed."
            )

# DISCLAIMER
st.divider()

st.caption(
    "Note: This is an educational Machine Learning prediction "
    "based only on CGPA and IQ. Actual placement outcomes depend "
    "on several other factors."
)

st.caption("Developed using Python, Scikit-learn and Streamlit.")
