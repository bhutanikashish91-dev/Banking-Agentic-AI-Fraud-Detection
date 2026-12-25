
import os
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
DOCUMENT_DIR = DATA_DIR / "banking_documents"
MODEL_DIR = BASE_DIR / "models"
VECTORSTORE_DIR = BASE_DIR / "vectorstore" / "banking_faiss"
REPORT_DIR = BASE_DIR / "reports"

MODEL_PATH = MODEL_DIR / "loan_model.pkl"

st.set_page_config(
    page_title="Banking AI Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =====================================================
# 2. DASHBOARD DESIGN
# =====================================================

st.markdown("""
<style>
:root {
    --navy:#10243A;
    --blue:#1D4ED8;
    --teal:#0F766E;
    --muted:#64748B;
    --line:#E2E8F0;
}
html, body, [class*="css"] {
    font-family:'Segoe UI', Arial, sans-serif;
}
.stApp {
    background:linear-gradient(180deg,#F7FAFE 0%,#F3F7FC 100%);
}
.block-container {
    max-width:1500px;
    padding-top:2rem;
    padding-bottom:3rem;
}
[data-testid="stSidebar"] {
    background:linear-gradient(180deg,#10243A 0%,#173B5B 100%);
}
[data-testid="stSidebar"] * {
    color:#EAF2FA !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color:#C7D5E4 !important;
}
[data-testid="stSidebar"] hr {
    border-color:rgba(255,255,255,.16);
}
[data-testid="stSidebar"] [role="radiogroup"] label {
    padding:.45rem .55rem;
    border-radius:9px;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background:rgba(255,255,255,.10);
}
.main-title {
    font-size:2rem;
    font-weight:800;
    color:var(--navy);
    letter-spacing:-.7px;
}
.sub-title {
    color:var(--muted);
    font-size:.98rem;
    margin-top:.25rem;
}
.eyebrow {
    color:#0F766E;
    font-size:.72rem;
    font-weight:800;
    letter-spacing:1.6px;
    text-transform:uppercase;
}
.hero-panel {
    padding:1.65rem 1.8rem;
    border-radius:18px;
    color:white;
    background:linear-gradient(115deg,#10243A 0%,#174A70 60%,#0F766E 100%);
    box-shadow:0 12px 32px rgba(16,36,58,.13);
    margin-bottom:1.2rem;
}
.hero-panel h1 {
    color:white;
    font-size:2rem;
    line-height:1.18;
    margin:.45rem 0 .55rem 0;
}
.hero-panel p {
    color:#D9E8F4;
    margin:0;
    font-size:.98rem;
}
.hero-tag {
    display:inline-block;
    border:1px solid rgba(255,255,255,.35);
    border-radius:30px;
    padding:.28rem .7rem;
    color:#EAF7F5;
    font-size:.72rem;
    letter-spacing:.7px;
    text-transform:uppercase;
}
.section-kicker {
    color:#0F766E;
    font-size:.72rem;
    font-weight:800;
    letter-spacing:1.4px;
    text-transform:uppercase;
    margin:1.25rem 0 .35rem 0;
}
.module-card {
    background:white;
    border:1px solid #E4EBF3;
    border-radius:15px;
    padding:1.05rem 1.1rem;
    min-height:155px;
    box-shadow:0 4px 14px rgba(15,35,60,.045);
}
.module-card h3 {
    color:#153653;
    font-size:1rem;
    margin:0 0 .45rem 0;
}
.module-card p {
    color:#64748B;
    font-size:.86rem;
    line-height:1.5;
    margin:0;
}
.module-number {
    color:#0F766E;
    font-weight:800;
    font-size:.72rem;
    letter-spacing:1px;
}
.status-pill {
    display:inline-block;
    padding:.25rem .58rem;
    border-radius:30px;
    font-size:.72rem;
    font-weight:700;
    background:#E7F6EF;
    color:#167447;
}
.status-pill.off {
    background:#FFF4E5;
    color:#9A5B00;
}
div[data-testid="stMetric"] {
    background:white;
    border:1px solid #E4EBF3;
    border-radius:14px;
    padding:14px 16px;
    box-shadow:0 4px 14px rgba(15,35,60,.04);
}
div[data-testid="stMetricLabel"] {
    color:#64748B;
    font-weight:600;
}
div[data-testid="stMetricValue"] {
    color:#153653;
}
.stButton > button, .stDownloadButton > button {
    border-radius:9px;
    font-weight:700;
}
.stButton > button[kind="primary"] {
    background:linear-gradient(90deg,#1D4ED8,#0F766E);
    border:0;
}
[data-testid="stDataFrame"] {
    border:1px solid #E2E8F0;
    border-radius:10px;
}
footer {
    visibility:hidden;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. SESSION STATE
# =====================================================

SESSION_DEFAULTS = {
    "vector_db": None,
    "loan_result": None,
    "fraud_result": None,
    "agent_result": None,
    "last_report": None,
}

for key, default_value in SESSION_DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = default_value


# =====================================================
# 4. HELPER FUNCTIONS
# =====================================================

def display_header(title, description):
    st.markdown(
        f'<div class="main-title">{title}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="sub-title">{description}</div>',
        unsafe_allow_html=True,
    )
    st.divider()


def save_report(report):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    filename = (
        REPORT_DIR
        / (
            "banking_assessment_"
            + datetime.now().strftime("%Y%m%d_%H%M%S")
            + ".txt"
        )
    )

    filename.write_text(
        report,
        encoding="utf-8",
    )

    return filename


def get_supported_document_count(folder):
    supported_extensions = {
        ".pdf", ".xlsx", ".xls", ".csv", ".json",
        ".png", ".jpg", ".jpeg", ".txt", ".docx",
    }

    if not folder.exists():
        return 0

    return sum(
        1
        for root, _, files in os.walk(folder)
        for name in files
        if Path(name).suffix.lower() in supported_extensions
    )


def get_fraud_anomaly_count(results):
    if not isinstance(results, pd.DataFrame):
        return 0

    if "fraud_flag" not in results.columns:
        return 0

    return int(
        (results["fraud_flag"] == "Potential anomaly").sum()
    )


def get_model_status():
    """Check whether the current loan model can actually be loaded."""
    if not MODEL_PATH.exists():
        return False, "Model file not found"

    try:
        from src.loan_prediction import load_loan_model

        load_loan_model()
        return True, "Model loaded successfully"

    except Exception as exc:
        return False, str(exc)


def format_currency(value):
    return f"₹{float(value):,.2f}"


def build_loan_profile(result):
    """Build a readable profile from the saved nine-feature result."""

    fields = [
        ("Monthly Income", "monthly_income", "currency"),
        ("Loan Amount", "loan_amount", "currency"),
        ("Credit Score", "credit_score", "number"),
        ("Previous Defaults", "previous_defaults", "number"),
        ("Existing Monthly EMI", "existing_monthly_emi", "currency"),
        ("Employment Tenure", "employment_tenure_years", "years"),
        ("Interest Rate", "interest_rate", "percent"),
        ("Loan Tenure", "loan_tenure_months", "months"),
        ("Average Bank Balance", "average_bank_balance", "currency"),
    ]

    rows = []

    for label, key, value_type in fields:
        value = result.get(key)

        if value is None:
            continue

        if value_type == "currency":
            display_value = format_currency(value)
        elif value_type == "years":
            display_value = f"{float(value):.1f} years"
        elif value_type == "percent":
            display_value = f"{float(value):.2f}%"
        elif value_type == "months":
            display_value = f"{int(value)} months"
        else:
            display_value = str(value)

        rows.append({
            "Feature": label,
            "Value": display_value,
        })

    return pd.DataFrame(rows)


def get_rag_source_details(source):
    """Handle source dictionaries and LangChain Document objects."""

    if hasattr(source, "metadata"):
        metadata = source.metadata or {}
        content = getattr(source, "page_content", "")
    elif isinstance(source, dict):
        metadata = source.get("metadata", {})
        content = (
            source.get("content")
            or source.get("page_content")
            or ""
        )
    else:
        return "Unknown source", str(source)

    if not isinstance(metadata, dict):
        metadata = {}

    document = (
        metadata.get("source")
        or metadata.get("file_name")
        or "Unknown source"
    )

    details = []

    if metadata.get("page") is not None:
        details.append(f"Page {metadata['page']}")

    if metadata.get("sheet"):
        details.append(f"Sheet: {metadata['sheet']}")

    if metadata.get("row") is not None:
        details.append(f"Row: {metadata['row']}")

    title = os.path.basename(str(document))

    if details:
        title += " — " + ", ".join(details)

    return title, content


# =====================================================
# 5. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.markdown(
    "<div style='font-size:1.45rem;font-weight:800'>🏦 Banking AI</div>",
    unsafe_allow_html=True,
)

st.sidebar.caption(
    "Banking Research and Loan Risk Intelligence"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Banking Research",
        "Loan Risk Assessment",
        "Fraud Detection",
        "Explainability",
        "Agent Workflow",
        "Final Assessment Report",
    ],
)

st.sidebar.divider()

st.sidebar.subheader("Technology Stack")

st.sidebar.markdown("""
- Python
- LangChain
- Ollama
- Qwen 2.5 1.5B
- FAISS
- LangGraph
- Scikit-learn
- Streamlit
""")

st.sidebar.caption(
    "Local AI Banking Intelligence System"
)


# =====================================================
# 6. DASHBOARD OVERVIEW
# =====================================================

if page == "Dashboard Overview":

    indexed_file_count = get_supported_document_count(
        DOCUMENT_DIR
    )

    rag_ready = (
        st.session_state.vector_db is not None
        or (
            (VECTORSTORE_DIR / "index.faiss").exists()
            and (VECTORSTORE_DIR / "index.pkl").exists()
        )
    )

    loan_model_ready, model_status_message = get_model_status()

    st.markdown("""
    <div class="hero-panel">
        <span class="hero-tag">Banking AI Research</span>
        <h1>Banking Research &amp; Risk Intelligence</h1>
        <p>
        An integrated research environment for document-grounded
        banking intelligence, credit-risk modelling, anomaly
        screening and agent-assisted review.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="eyebrow">Research environment</div>',
        unsafe_allow_html=True,
    )

    st.markdown("## System at a glance")

    k1, k2, k3, k4 = st.columns(4)

    with k1:
        st.metric("Knowledge Files", indexed_file_count)

    with k2:
        st.metric(
            "RAG Knowledge Base",
            "Ready" if rag_ready else "Not built",
        )

    with k3:
        st.metric(
            "Loan Model",
            "Available" if loan_model_ready else "Not trained",
        )

    with k4:
        st.metric("AI Orchestration", "LangGraph")

    if not loan_model_ready:
        st.caption(f"Loan model status: {model_status_message}")

    st.markdown(
        '<div class="section-kicker">Platform architecture</div>',
        unsafe_allow_html=True,
    )

    st.markdown("## Integrated Intelligence Modules")

    cards = [
        (
            "01",
            "Banking Research & RAG",
            "Multi-format document ingestion, semantic retrieval, grounded question answering and source inspection.",
        ),
        (
            "02",
            "Loan Risk Assessment",
            "Nine-feature machine-learning prediction with calibrated default probabilities.",
        ),
        (
            "03",
            "Fraud / Anomaly Screening",
            "Isolation Forest-based screening to identify unusual application patterns.",
        ),
        (
            "04",
            "Explainable Modelling",
            "Permutation feature importance and review of loan assessment outputs.",
        ),
        (
            "05",
            "Agentic Review Workflow",
            "Sequential credit-risk, research and decision-support agents.",
        ),
        (
            "06",
            "Assessment & Audit Report",
            "Consolidated module findings and downloadable academic assessment report.",
        ),
    ]

    for row_start in (0, 3):
        cols = st.columns(3, gap="medium")

        for col, item in zip(
            cols,
            cards[row_start:row_start + 3],
        ):
            number, title, description = item

            with col:
                st.markdown(
                    f"""
                    <div class="module-card">
                        <div class="module-number">MODULE {number}</div>
                        <h3>{title}</h3>
                        <p>{description}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown(
        '<div class="section-kicker">Runtime diagnostics</div>',
        unsafe_allow_html=True,
    )

    st.markdown("## Local Component Status")

    status_items = [
        (
            "FAISS Vector Index",
            rag_ready,
            "Saved index or active session database",
        ),
        (
            "Loan Prediction Model",
            loan_model_ready,
            model_status_message,
        ),
        (
            "Banking Document Directory",
            DOCUMENT_DIR.is_dir(),
            str(DOCUMENT_DIR),
        ),
        (
            "Agent Workflow Module",
            (BASE_DIR / "agents" / "banking_workflow.py").exists(),
            "agents/banking_workflow.py",
        ),
    ]

    status_cols = st.columns(2)

    for idx, (label, ready, detail) in enumerate(status_items):
        with status_cols[idx % 2]:
            with st.container(border=True):
                left, right = st.columns([3, 1])

                with left:
                    st.markdown(f"**{label}**")
                    st.caption(detail)

                with right:
                    if ready:
                        st.markdown(
                            '<span class="status-pill">AVAILABLE</span>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            '<span class="status-pill off">CHECK SETUP</span>',
                            unsafe_allow_html=True,
                        )

    st.info(
        "Research integrity: this is an academic proof of concept. "
        "Predictions and anomaly flags are decision-support signals, "
        "not validated lending decisions or proof of fraud."
    )


# =====================================================
# 7. BANKING RESEARCH - RAG
# =====================================================

elif page == "Banking Research":

    display_header(
        "Banking Research Intelligence",
        "LangChain + Ollama + FAISS document intelligence",
    )

    DOCUMENT_DIR.mkdir(parents=True, exist_ok=True)

    supported_file_types = [
        "pdf", "xlsx", "xls", "csv", "json",
        "png", "jpg", "jpeg", "txt", "docx",
    ]

    st.subheader("Upload Banking Research Documents")

    st.write(
        "Upload banking policies, RBI guidelines, research papers, "
        "Excel records, CSV files, JSON files, images, text files "
        "or Word documents."
    )

    uploaded_files = st.file_uploader(
        "Select banking documents",
        type=supported_file_types,
        accept_multiple_files=True,
        key="banking_research_uploader",
    )

    if uploaded_files:

        st.caption(f"{len(uploaded_files)} file(s) selected.")

        for uploaded_file in uploaded_files:
            st.write(f"📄 {uploaded_file.name}")

        if st.button(
            "Save Uploaded Documents",
            key="save_banking_documents",
        ):
            try:
                saved_files = []

                for uploaded_file in uploaded_files:
                    safe_filename = Path(
                        uploaded_file.name
                    ).name

                    file_path = DOCUMENT_DIR / safe_filename

                    file_path.write_bytes(
                        uploaded_file.getbuffer()
                    )

                    saved_files.append(safe_filename)

                st.success(
                    f"{len(saved_files)} file(s) saved successfully."
                )

                with st.expander("Saved file names"):
                    for filename in saved_files:
                        st.write(filename)

            except Exception as exc:
                st.error(f"File upload error: {exc}")

    st.divider()

    st.subheader("Build / Refresh Banking Knowledge Base")

    st.caption(
        "Processes the supported files currently stored in "
        "data/banking_documents."
    )

    if st.button(
        "Process Banking Documents",
        type="primary",
        key="process_banking_documents",
    ):
        try:
            from src.rag_engine import build_database

            with st.spinner(
                "Extracting content and building FAISS database..."
            ):
                st.session_state.vector_db = build_database()

            st.success(
                "Banking knowledge base created successfully."
            )

        except Exception as exc:
            st.error(f"RAG processing error: {exc}")

    st.divider()

    st.subheader("Ask Banking Research Questions")

    question = st.text_area(
        "Enter your question",
        placeholder=(
            "What are the major factors responsible "
            "for loan defaults?"
        ),
        height=100,
        key="banking_research_question",
    )

    if st.button(
        "Generate Research Answer",
        key="generate_research_answer",
    ):

        if not question.strip():
            st.warning("Please enter a question.")

        else:
            try:
                from src.rag_engine import (
                    get_database,
                    ask_question,
                )

                if st.session_state.vector_db is None:
                    st.session_state.vector_db = get_database()

                with st.spinner(
                    "Searching documents and generating answer..."
                ):
                    result = ask_question(
                        question,
                        st.session_state.vector_db,
                    )

                if not isinstance(result, dict):
                    raise TypeError(
                        "ask_question() must return a dictionary "
                        "containing 'answer' and optionally 'sources'."
                    )

                st.subheader("AI Generated Answer")

                st.write(
                    result.get(
                        "answer",
                        "No answer was returned.",
                    )
                )

                st.subheader("Supporting Documents")

                sources = result.get("sources", [])

                if not sources:
                    st.info(
                        "No source details were returned. "
                        "Check ask_question() in rag_engine.py."
                    )

                for source_index, source in enumerate(
                    sources,
                    start=1,
                ):
                    source_title, source_content = (
                        get_rag_source_details(source)
                    )

                    with st.expander(
                        f"{source_index}. {source_title}"
                    ):
                        if source_content:
                            st.write(source_content)
                        else:
                            st.info("No extracted source text available.")

            except Exception as exc:
                st.error(f"Research error: {exc}")


# =====================================================
# 8. LOAN RISK ASSESSMENT - NINE FEATURES
# =====================================================

elif page == "Loan Risk Assessment":

    display_header(
        "Loan Default Risk Assessment",
        "Nine-feature explainable and calibrated machine-learning model",
    )

    model_ready, model_message = get_model_status()

    if not model_ready:

        st.warning(
            "Loan model is not available. Train it first using "
            "`python -m src.loan_prediction` from your project root."
        )

        st.caption(model_message)

    else:

        st.subheader("Customer Financial Information")

        st.caption(
            "Enter the nine financial and employment attributes "
            "required by the latest loan prediction model."
        )

        with st.form("loan_form"):

            col1, col2, col3 = st.columns(3)

            with col1:

                monthly_income = st.number_input(
                    "Monthly Income (₹)",
                    min_value=1,
                    max_value=10000000,
                    value=60000,
                    step=1000,
                )

                loan_amount = st.number_input(
                    "Loan Amount (₹)",
                    min_value=1,
                    max_value=100000000,
                    value=500000,
                    step=10000,
                )

                credit_score = st.number_input(
                    "Credit Score",
                    min_value=300,
                    max_value=900,
                    value=720,
                )

            with col2:

                previous_defaults = st.number_input(
                    "Previous Defaults",
                    min_value=0,
                    max_value=50,
                    value=0,
                )

                existing_monthly_emi = st.number_input(
                    "Existing Monthly EMI (₹)",
                    min_value=0,
                    max_value=10000000,
                    value=10000,
                    step=500,
                )

                employment_tenure_years = st.number_input(
                    "Employment Tenure (Years)",
                    min_value=0.0,
                    max_value=60.0,
                    value=5.0,
                    step=0.5,
                )

            with col3:

                interest_rate = st.number_input(
                    "Interest Rate (%)",
                    min_value=0.0,
                    max_value=50.0,
                    value=10.5,
                    step=0.25,
                )

                loan_tenure_months = st.number_input(
                    "Loan Tenure (Months)",
                    min_value=1,
                    max_value=600,
                    value=60,
                )

                average_bank_balance = st.number_input(
                    "Average Bank Balance (₹)",
                    min_value=0,
                    max_value=100000000,
                    value=100000,
                    step=5000,
                )

            submitted = st.form_submit_button(
                "Predict Loan Default Risk",
                type="primary",
            )

        if submitted:

            try:
                from src.loan_prediction import (
                    load_loan_model,
                    predict_loan_default,
                )

                # Exact feature schema required by loan_prediction.py
                customer_data = {
                    "monthly_income": monthly_income,
                    "loan_amount": loan_amount,
                    "credit_score": credit_score,
                    "previous_defaults": previous_defaults,
                    "existing_monthly_emi": existing_monthly_emi,
                    "employment_tenure_years": employment_tenure_years,
                    "interest_rate": interest_rate,
                    "loan_tenure_months": loan_tenure_months,
                    "average_bank_balance": average_bank_balance,
                }

                with st.spinner(
                    "Calculating calibrated loan default probability..."
                ):

                    model = load_loan_model()

                    prediction = predict_loan_default(
                        input_data=customer_data,
                        model=model,
                    )

                if not isinstance(prediction, dict):
                    raise TypeError(
                        "Expected a single-application prediction dictionary."
                    )

                # Store inputs and prediction together.
                st.session_state.loan_result = {
                    **customer_data,
                    **prediction,
                    "assessment_time": datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                }

                st.success(
                    "Loan risk assessment completed successfully."
                )

            except Exception as exc:
                st.error(f"Prediction error: {exc}")

        # Always read the saved result, not current form variables.
        result = st.session_state.loan_result

        if result:

            st.divider()

            st.subheader("Prediction Results")

            default_probability = (
                result["estimated_default_probability"] * 100
            )

            non_default_probability = (
                result["estimated_non_default_probability"] * 100
            )

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Estimated Default Probability",
                    f"{default_probability:.2f}%",
                )

            with col2:
                st.metric(
                    "Estimated Non-Default Probability",
                    f"{non_default_probability:.2f}%",
                )

            with col3:
                st.metric(
                    "Risk Category",
                    result["risk_category"],
                )

            st.progress(
                min(max(default_probability / 100, 0), 1)
            )

            st.caption(
                "Configured decision threshold: "
                f"{result.get('decision_threshold', 0.5):.2f}"
            )

            if result["predicted_default_class"] == 1:
                st.error(
                    "The model predicts the default class "
                    "at the configured decision threshold."
                )
            else:
                st.success(
                    "The model predicts the non-default class "
                    "at the configured decision threshold."
                )

            st.subheader("Application Financial Profile")

            profile_data = build_loan_profile(result)

            st.dataframe(
                profile_data,
                use_container_width=True,
                hide_index=True,
            )

            st.caption(
                "Assessment generated: "
                f"{result.get('assessment_time', 'Not available')}"
            )

            st.warning(
                "Academic research prototype: the probability is a "
                "model estimate, not a guarantee of default. Risk bands "
                "are illustrative and are not an approved lending policy."
            )

            if st.button(
                "Clear Saved Loan Assessment",
                key="clear_loan_assessment",
            ):
                st.session_state.loan_result = None
                st.rerun()


# =====================================================
# 9. FRAUD DETECTION
# =====================================================

elif page == "Fraud Detection":

    display_header(
        "Banking Fraud Detection",
        "Isolation Forest-based application anomaly detection",
    )

    st.info(
        "Upload a CSV containing multiple loan applications. "
        "The model identifies unusual patterns for further investigation."
    )

    uploaded_csv = st.file_uploader(
        "Upload Loan Application CSV",
        type=["csv"],
        key="fraud_csv_uploader",
    )

    if uploaded_csv:

        try:
            fraud_data = pd.read_csv(uploaded_csv)

            required_columns = [
                "loan_amount",
                "monthly_income",
                "previous_defaults",
            ]

            missing_columns = [
                column
                for column in required_columns
                if column not in fraud_data.columns
            ]

            if missing_columns:

                st.error(
                    "CSV is missing required columns: "
                    + ", ".join(missing_columns)
                )

            elif len(fraud_data) < 5:

                st.warning(
                    "Upload at least five records for this demonstration. "
                    "A larger representative dataset is recommended."
                )

            else:

                st.subheader("Uploaded Applications")

                st.dataframe(
                    fraud_data.head(20),
                    use_container_width=True,
                )

                if st.button(
                    "Detect Suspicious Applications",
                    type="primary",
                    key="detect_fraud",
                ):

                    try:
                        from src.fraud_detection import (
                            detect_suspicious_applications,
                        )

                        numeric_data = fraud_data[
                            required_columns
                        ].apply(
                            pd.to_numeric,
                            errors="coerce",
                        )

                        values = numeric_data.to_numpy(
                            dtype=float
                        )

                        if not np.isfinite(values).all():

                            st.error(
                                "CSV contains missing or invalid numeric values."
                            )

                        else:

                            with st.spinner(
                                "Screening applications for unusual patterns..."
                            ):

                                results = detect_suspicious_applications(
                                    numeric_data
                                )

                            if not isinstance(results, pd.DataFrame):
                                raise TypeError(
                                    "detect_suspicious_applications() "
                                    "must return a DataFrame."
                                )

                            st.session_state.fraud_result = results

                            st.subheader("Anomaly Screening Results")

                            st.dataframe(
                                results,
                                use_container_width=True,
                            )

                            anomaly_count = get_fraud_anomaly_count(
                                results
                            )

                            normal_count = (
                                len(results) - anomaly_count
                            )

                            col1, col2 = st.columns(2)

                            with col1:
                                st.metric(
                                    "Potential Anomalies",
                                    anomaly_count,
                                )

                            with col2:
                                st.metric(
                                    "Other Applications",
                                    normal_count,
                                )

                            st.warning(
                                "An anomaly is not proof of fraud. "
                                "Flagged applications require investigation."
                            )

                    except Exception as exc:
                        st.error(
                            f"Fraud detection error: {exc}"
                        )

        except Exception as exc:
            st.error(f"CSV processing error: {exc}")

    else:

        st.caption(
            "Expected CSV columns: loan_amount, monthly_income, "
            "previous_defaults."
        )

    # Display previously generated results after reruns.
    saved_fraud_result = st.session_state.fraud_result

    if isinstance(saved_fraud_result, pd.DataFrame):

        st.divider()
        st.subheader("Latest Saved Anomaly Results")

        st.dataframe(
            saved_fraud_result,
            use_container_width=True,
        )

        st.download_button(
            "Download Anomaly Results",
            data=saved_fraud_result.to_csv(index=False),
            file_name="banking_anomaly_results.csv",
            mime="text/csv",
        )


# =====================================================
# 10. EXPLAINABILITY
# =====================================================

elif page == "Explainability":

    display_header(
        "Model Explainability",
        "Understand which features influence the loan prediction model",
    )

    model_ready, model_message = get_model_status()

    if not model_ready:

        st.warning("Please train the loan prediction model first.")
        st.caption(model_message)

    else:

        try:
            from src.loan_prediction import (
                get_feature_importance,
                get_model_evaluation,
                get_model_comparison,
            )

            importance = get_feature_importance()

            st.subheader(
                "Global Permutation Feature Importance"
            )

            if not importance.empty:

                st.dataframe(
                    importance,
                    use_container_width=True,
                    hide_index=True,
                )

                if {
                    "feature",
                    "importance_mean",
                }.issubset(importance.columns):

                    chart_data = importance.set_index(
                        "feature"
                    )[["importance_mean"]]

                    st.bar_chart(chart_data)

            else:
                st.info(
                    "No feature importance results are available."
                )

            st.caption(
                "Permutation importance measures the change in model "
                "performance when a feature is shuffled. It indicates "
                "model reliance, not causality."
            )

            st.divider()

            st.subheader("Model Evaluation Metrics")

            evaluation = get_model_evaluation()

            st.write(
                "Selected model:",
                evaluation.get(
                    "selected_model",
                    "Not available",
                ),
            )

            metric_names = [
                ("ROC-AUC", "roc_auc"),
                ("Average Precision", "average_precision"),
                ("Accuracy", "accuracy"),
                ("Precision", "precision"),
                ("Recall", "recall"),
                ("F1 Score", "f1_score"),
                ("Brier Score", "brier_score"),
            ]

            metric_cols = st.columns(4)

            for index, (label, key) in enumerate(metric_names):

                with metric_cols[index % 4]:

                    value = evaluation.get(key)

                    if value is not None:
                        st.metric(
                            label,
                            f"{value:.4f}",
                        )

            with st.expander("Confusion Matrix"):
                st.json(
                    evaluation.get(
                        "confusion_matrix",
                        "Not available",
                    )
                )

            with st.expander("Classification Report"):
                st.json(
                    evaluation.get(
                        "classification_report",
                        "Not available",
                    )
                )

            st.divider()

            st.subheader("Comparative Model Evaluation")

            comparison = get_model_comparison()

            st.dataframe(
                comparison,
                use_container_width=True,
                hide_index=True,
            )

            if st.session_state.loan_result:

                st.divider()

                st.subheader("Latest Loan Assessment")

                st.json(
                    st.session_state.loan_result
                )

            else:

                st.info(
                    "Run a loan prediction to view its latest assessment."
                )

        except Exception as exc:
            st.error(f"Explainability error: {exc}")


# =====================================================
# 11. LANGGRAPH AGENT WORKFLOW
# =====================================================

elif page == "Agent Workflow":

    display_header(
        "Agentic Banking Risk Workflow",
        "LangGraph-based research, credit risk and decision support",
    )

    st.info(
        "This workflow uses the existing lightweight Python-based agents. "
        "It does not load an additional language model."
    )

    st.subheader("Customer Information")

    with st.form("agent_form"):

        col1, col2, col3 = st.columns(3)

        with col1:
            income = st.number_input(
                "Customer Monthly Income (₹)",
                min_value=1,
                value=60000,
                key="agent_income",
            )

        with col2:
            loan_amount = st.number_input(
                "Loan Amount (₹)",
                min_value=1,
                value=200000,
                key="agent_loan_amount",
            )

        with col3:
            credit_score = st.number_input(
                "Credit Score",
                min_value=300,
                max_value=900,
                value=720,
                key="agent_credit_score",
            )

        submitted = st.form_submit_button(
            "Execute Agent Workflow",
            type="primary",
        )

    if submitted:

        try:
            from agents.banking_workflow import banking_app

            with st.spinner(
                "Executing banking agents..."
            ):

                result = banking_app.invoke({
                    "customer_income": float(income),
                    "loan_amount": float(loan_amount),
                    "credit_score": int(credit_score),
                    "risk_result": "",
                    "research_result": "",
                    "final_report": "",
                })

            st.session_state.agent_result = result

            st.success("Agent workflow completed.")

        except Exception as exc:
            st.error(f"Agent workflow error: {exc}")

    result = st.session_state.agent_result

    if result:

        st.divider()

        st.subheader("Credit Risk Agent")

        st.write(
            result.get(
                "risk_result",
                "No output returned.",
            )
        )

        st.subheader("Research Agent")

        st.write(
            result.get(
                "research_result",
                "No output returned.",
            )
        )

        st.subheader("Decision Support Agent")

        st.text(
            result.get(
                "final_report",
                "No final report returned.",
            )
        )


# =====================================================
# 12. FINAL ASSESSMENT REPORT
# =====================================================

elif page == "Final Assessment Report":

    display_header(
        "Final Banking Assessment Report",
        "Consolidated assessment for academic and human review",
    )

    st.subheader("Assessment Summary")

    loan_result = st.session_state.loan_result
    fraud_result = st.session_state.fraud_result
    agent_result = st.session_state.agent_result

    has_loan = isinstance(loan_result, dict)
    has_fraud = isinstance(fraud_result, pd.DataFrame)
    has_agent = isinstance(agent_result, dict)

    if not any([has_loan, has_fraud, has_agent]):

        st.info(
            "Run at least one assessment module before generating a report."
        )

    else:

        report_parts = []

        report_parts.append(
            "BANKING RESEARCH AND RISK INTELLIGENCE REPORT"
        )

        report_parts.append(
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        )

        report_parts.append("=" * 60)

        # -------------------------------------------------
        # LOAN ASSESSMENT
        # -------------------------------------------------

        if has_loan:

            report_parts.append("\nLOAN RISK ASSESSMENT")

            for row in build_loan_profile(loan_result).itertuples(
                index=False
            ):
                report_parts.append(
                    f"{row.Feature}: {row.Value}"
                )

            report_parts.append(
                "Estimated Default Probability: "
                f"{loan_result['estimated_default_probability']:.2%}"
            )

            report_parts.append(
                "Estimated Non-Default Probability: "
                f"{loan_result['estimated_non_default_probability']:.2%}"
            )

            report_parts.append(
                "Predicted Default Class: "
                f"{loan_result['predicted_default_class']}"
            )

            report_parts.append(
                f"Risk Category: {loan_result['risk_category']}"
            )

            report_parts.append(
                "Decision Threshold: "
                f"{loan_result.get('decision_threshold', 0.5):.2f}"
            )

            report_parts.append(
                "Assessment Time: "
                f"{loan_result.get('assessment_time', 'Not available')}"
            )

        # -------------------------------------------------
        # FRAUD / ANOMALY SCREENING
        # -------------------------------------------------

        if has_fraud:

            report_parts.append(
                "\nFRAUD / ANOMALY SCREENING"
            )

            anomaly_count = get_fraud_anomaly_count(
                fraud_result
            )

            report_parts.append(
                f"Applications Analyzed: {len(fraud_result)}"
            )

            report_parts.append(
                f"Potential Anomalies: {anomaly_count}"
            )

            report_parts.append(
                f"Other Applications: {len(fraud_result) - anomaly_count}"
            )

        # -------------------------------------------------
        # AGENT WORKFLOW
        # -------------------------------------------------

        if has_agent:

            report_parts.append("\nAGENT WORKFLOW")

            report_parts.append(
                "Credit Risk Agent: "
                + str(agent_result.get("risk_result", "Not available"))
            )

            report_parts.append(
                "Research Agent: "
                + str(agent_result.get("research_result", "Not available"))
            )

            report_parts.append(
                "Decision Support Agent: "
                + str(agent_result.get("final_report", "Not available"))
            )

        # -------------------------------------------------
        # DISCLAIMER
        # -------------------------------------------------

        report_parts.append("\nIMPORTANT DISCLAIMER")

        report_parts.append(
            "This is an academic research prototype. Model "
            "probabilities and anomaly flags are not validated "
            "banking decisions or proof of fraud. Human review, "
            "representative data and independent validation are required."
        )

        final_report = "\n".join(report_parts)

        st.session_state.last_report = final_report

        st.text_area(
            "Generated Assessment",
            value=final_report,
            height=450,
        )

        col1, col2 = st.columns(2)

        with col1:

            if st.button(
                "Save Assessment Report",
                type="primary",
            ):

                try:
                    filename = save_report(final_report)

                    st.success(
                        f"Report saved successfully: {filename}"
                    )

                except Exception as exc:
                    st.error(
                        f"Report saving error: {exc}"
                    )

        with col2:

            st.download_button(
                label="Download Assessment Report",
                data=final_report,
                file_name="banking_assessment_report.txt",
                mime="text/plain",
            )


# =====================================================
# 13. FOOTER
# =====================================================

st.sidebar.divider()

st.sidebar.caption(
    "Banking AI Research Project | Academic Prototype"
)

st.sidebar.caption(
    "Powered by Python, LangChain, Ollama and LangGraph"
)
