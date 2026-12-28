
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import streamlit.components.v1 as components
import sklearn
import numpy as np
import scipy


# Import custom model class before loading pickle
from networksecurity.utils.main_utils.ml_utils.model.estimator import NetworkModel


# --------------------------------------------------
# 1. Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Network Security",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ Network Security System")
st.subheader("Phishing Website Detection")

st.write(
    "Upload network security data or use the existing test.csv "
    "to perform batch predictions."
)

st.write("### Environment Diagnostics")
st.write("scikit-learn:", sklearn.__version__)
st.write("NumPy:", np.__version__)
st.write("Pandas:", pd.__version__)
st.write("SciPy:", scipy.__version__)
st.write("Joblib:", joblib.__version__)


# --------------------------------------------------
# 2. Project Paths
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    ROOT_DIR / "Artifacts" / "model_trainer"
    / "trained_model" / "model.pkl"
)

PREPROCESSOR_PATH = (
    ROOT_DIR / "Artifacts" / "data_transformation"
    / "transformed_object" / "preprocessing.pkl"
)

TEST_DATA_PATH = ROOT_DIR / "valid_data" / "test.csv"

HTML_PATH = ROOT_DIR / "templates" / "table.html"


# --------------------------------------------------
# 3. Expected Input Features
# --------------------------------------------------

FEATURE_COLUMNS = [
    "having_IP_Address",
    "URL_Length",
    "Shortining_Service",
    "having_At_Symbol",
    "double_slash_redirecting",
    "Prefix_Suffix",
    "having_Sub_Domain",
    "SSLfinal_State",
    "Domain_registeration_length",
    "Favicon",
    "port",
    "HTTPS_token",
    "Request_URL",
    "URL_of_Anchor",
    "Links_in_tags",
    "SFH",
    "Submitting_to_email",
    "Abnormal_URL",
    "Redirect",
    "on_mouseover",
    "RightClick",
    "popUpWidnow",
    "Iframe",
    "age_of_domain",
    "DNSRecord",
    "web_traffic",
    "Page_Rank",
    "Google_Index",
    "Links_pointing_to_page",
    "Statistical_report"
]


# --------------------------------------------------
# 4. Load Trained Model
# --------------------------------------------------

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(
            f"Preprocessor file not found: {PREPROCESSOR_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    preprocessor = joblib.load(PREPROCESSOR_PATH)

    print("LOADED MODEL TYPE:", type(model))
    print("LOADED PREPROCESSOR TYPE:", type(preprocessor))

    # Model file should contain a NetworkModel instance
    if isinstance(model, NetworkModel):
        network_model = model
    else:
        network_model = NetworkModel(
            preprocessor=preprocessor,
            model=model
        )

    print("NETWORK MODEL TYPE:", type(network_model))
    print("INNER MODEL TYPE:", type(network_model.model))

    return network_model


# --------------------------------------------------
# 5. Prepare Input Data
# --------------------------------------------------

def prepare_data(data):

    data = data.copy()

    # Remove target column if present
    if "Result" in data.columns:
        data = data.drop(columns=["Result"])

    missing_columns = [
        col for col in FEATURE_COLUMNS
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Maintain training feature order
    data = data[FEATURE_COLUMNS]

    return data


# --------------------------------------------------
# 6. Batch Prediction
# --------------------------------------------------

def predict_data(data, model):

    predictions = model.predict(data)

    result = data.copy()

    result["Prediction"] = predictions

    return result


# --------------------------------------------------
# 7. Display HTML Table
# --------------------------------------------------

def display_html_table(result_data):

    if not HTML_PATH.exists():

        st.warning(
            "HTML template not found. Showing default table."
        )

        st.dataframe(
            result_data,
            width="stretch"
        )

        return

    table_html = result_data.to_html(
        index=False,
        border=0,
        classes="prediction-table"
    )

    with open(HTML_PATH, "r", encoding="utf-8") as file:
        html_template = file.read()

    final_html = html_template.replace(
        "{{ table | safe }}",
        table_html
    )

    components.html(
        final_html,
        height=600,
        scrolling=True
    )


# --------------------------------------------------
# 8. Sidebar
# --------------------------------------------------

with st.sidebar:

    st.title("Project Information")

    st.write("Network Security ML Pipeline")

    st.markdown("""
    **Pipeline Components**

    - Data Ingestion
    - Data Validation
    - Data Transformation
    - Model Training
    - Batch Prediction
    """)

    st.divider()

    st.caption("Built using Python and Streamlit")


# --------------------------------------------------
# 9. Select Prediction Source
# --------------------------------------------------

st.header("Batch Prediction")

prediction_option = st.radio(
    "Select input source:",
    ["Upload CSV", "Use Existing Test CSV"]
)

input_data = None

if prediction_option == "Upload CSV":

    uploaded_file = st.file_uploader(
        "Upload network security CSV",
        type=["csv"]
    )

    if uploaded_file is not None:
        input_data = pd.read_csv(uploaded_file)

else:

    if TEST_DATA_PATH.exists():

        input_data = pd.read_csv(TEST_DATA_PATH)

        st.success(
            "Existing test.csv loaded successfully!"
        )

    else:

        st.error(
            f"test.csv not found at: {TEST_DATA_PATH}"
        )


# --------------------------------------------------
# 10. Batch Prediction
# --------------------------------------------------

if input_data is not None:

    st.subheader("Input Dataset")

    st.write(f"Total Records: {len(input_data)}")

    st.dataframe(
        input_data.head(10),
        width="stretch"
    )

    if st.button(
        "Generate Predictions",
        type="primary"
    ):

        try:

            with st.spinner("Generating predictions..."):

                prepared_data = prepare_data(input_data)

                model = load_model()

                result_data = predict_data(
                    prepared_data,
                    model
                )

            st.success(
                "Predictions generated successfully!"
            )

            st.subheader("Prediction Results")

            st.write(
                f"Total Predictions: {len(result_data)}"
            )

            # Display results directly in Streamlit
            st.dataframe(
                result_data,
                width="stretch"
            )

            # Display HTML table if template exists
            with st.expander("View HTML Prediction Table"):

                display_html_table(result_data)

        except Exception as e:

            
            st.error(f"Prediction Error: {str(e)}")
            st.exception(e)

else:

    st.info(
        "Please provide a dataset to continue."
    )


# --------------------------------------------------
# 11. Footer
# --------------------------------------------------

st.divider()

st.caption(
    "Network Security | Machine Learning Batch Prediction"
)
