
import os
from datetime import datetime

import streamlit as st
import pandas as pd


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Banking AI Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. CUSTOM DASHBOARD DESIGN
# =====================================================

st.markdown("""
<style>
:root { --navy:#10243A; --blue:#1D4ED8; --teal:#0F766E; --muted:#64748B; --line:#E2E8F0; }
html, body, [class*="css"] { font-family: 'Segoe UI', Arial, sans-serif; }
.stApp { background: linear-gradient(180deg,#F7FAFE 0%,#F3F7FC 100%); }
.block-container { max-width: 1500px; padding-top: 2.0rem; padding-bottom: 3rem; }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#10243A 0%,#173B5B 100%); }
[data-testid="stSidebar"] * { color: #EAF2FA !important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#C7D5E4 !important; }
[data-testid="stSidebar"] hr { border-color:rgba(255,255,255,.16); }
[data-testid="stSidebar"] [role="radiogroup"] label { padding: .45rem .55rem; border-radius: 9px; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background:rgba(255,255,255,.10); }
.main-title { font-family:'Segoe UI', Arial, sans-serif; font-size:2rem; font-weight:800; color:var(--navy); letter-spacing:-.7px; }
.sub-title { color:var(--muted); font-size:.98rem; margin-top:.25rem; }
.eyebrow { color:#0F766E; font-size:.72rem; font-weight:800; letter-spacing:1.6px; text-transform:uppercase; }
.hero-panel { padding:1.65rem 1.8rem; border-radius:18px; color:white; background:linear-gradient(115deg,#10243A 0%,#174A70 60%,#0F766E 100%); box-shadow:0 12px 32px rgba(16,36,58,.13); margin-bottom:1.2rem; }
.hero-panel h1 { color:white; font-family:'Segoe UI', Arial, sans-serif; font-size:2rem; line-height:1.18; margin:.45rem 0 .55rem 0; }
.hero-panel p { color:#D9E8F4; margin:0; font-size:.98rem; }
.hero-tag { display:inline-block; border:1px solid rgba(255,255,255,.35); border-radius:30px; padding:.28rem .7rem; color:#EAF7F5; font-size:.72rem; letter-spacing:.7px; text-transform:uppercase; }
.section-kicker { color:#0F766E; font-size:.72rem; font-weight:800; letter-spacing:1.4px; text-transform:uppercase; margin:1.25rem 0 .35rem 0; }
.module-card { background:white; border:1px solid #E4EBF3; border-radius:15px; padding:1.05rem 1.1rem; min-height:155px; box-shadow:0 4px 14px rgba(15,35,60,.045); }
.module-card h3 { color:#153653; font-size:1rem; margin:0 0 .45rem 0; }
.module-card p { color:#64748B; font-size:.86rem; line-height:1.5; margin:0; }
.module-number { color:#0F766E; font-weight:800; font-size:.72rem; letter-spacing:1px; }
.status-pill { display:inline-block; padding:.25rem .58rem; border-radius:30px; font-size:.72rem; font-weight:700; background:#E7F6EF; color:#167447; }
.status-pill.off { background:#FFF4E5; color:#9A5B00; }
div[data-testid="stMetric"] { background:white; border:1px solid #E4EBF3; border-radius:14px; padding:14px 16px; box-shadow:0 4px 14px rgba(15,35,60,.04); }
div[data-testid="stMetricLabel"] { color:#64748B; font-weight:600; }
div[data-testid="stMetricValue"] { color:#153653; font-family:'Segoe UI', Arial, sans-serif; }
div[data-testid="stVerticalBlockBorderWrapper"] { border-color:#E2E8F0 !important; border-radius:14px !important; }
.stButton > button, .stDownloadButton > button { border-radius:9px; font-weight:700; }
.stButton > button[kind="primary"] { background:linear-gradient(90deg,#1D4ED8,#0F766E); border:0; }
[data-testid="stDataFrame"] { border:1px solid #E2E8F0; border-radius:10px; }
footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)



# =====================================================
# 3. SESSION STATE
# =====================================================

if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

if "loan_result" not in st.session_state:
    st.session_state.loan_result = None

if "fraud_result" not in st.session_state:
    st.session_state.fraud_result = None

if "agent_result" not in st.session_state:
    st.session_state.agent_result = None

if "last_report" not in st.session_state:
    st.session_state.last_report = None


# =====================================================
# 4. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.markdown("<div style='font-size:1.45rem;font-weight:800;letter-spacing:-.4px'>🏦 Banking AI</div>", unsafe_allow_html=True)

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
        "Final Assessment Report"
    ]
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
# 5. HELPER FUNCTIONS
# =====================================================

def display_header(title, description):

    st.markdown(
        f'<div class="main-title">{title}</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="sub-title">{description}</div>',
        unsafe_allow_html=True
    )

    st.divider()


def save_report(report):

    os.makedirs("reports", exist_ok=True)

    filename = (
        "reports/banking_assessment_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
        + ".txt"
    )

    with open(filename, "w", encoding="utf-8") as file:
        file.write(report)

    return filename


# =====================================================
# 6. DASHBOARD OVERVIEW — RESEARCH CONSOLE
# =====================================================

if page == "Dashboard Overview":

    document_folder = "data/banking_documents"
    supported_extensions = {".pdf", ".xlsx", ".xls", ".csv", ".json", ".png", ".jpg", ".jpeg", ".txt", ".docx"}
    indexed_file_count = 0
    if os.path.isdir(document_folder):
        indexed_file_count = sum(
            1
            for root, _, files in os.walk(document_folder)
            for name in files
            if os.path.splitext(name)[1].lower() in supported_extensions
        )

    rag_ready = st.session_state.vector_db is not None or (
        os.path.exists("vectorstore/banking_faiss/index.faiss")
        and os.path.exists("vectorstore/banking_faiss/index.pkl")
    )
    loan_model_ready = os.path.exists("models/loan_model.pkl")

    st.markdown("""
    <div class="hero-panel">
        <span class="hero-tag">M.Tech Research Prototype · Local AI System</span>
        <h1>Banking Research &amp; Risk Intelligence</h1>
        <p>An integrated research environment for document-grounded banking intelligence,
        credit-risk modelling, anomaly screening and agent-assisted review.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="eyebrow">Research environment</div>', unsafe_allow_html=True)
    st.markdown("## System at a glance")
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Knowledge files", indexed_file_count, help="Supported files currently present in data/banking_documents.")
    with k2:
        st.metric("RAG knowledge base", "Ready" if rag_ready else "Not built", help="Checks the current session or saved FAISS index files.")
    with k3:
        st.metric("Loan model", "Available" if loan_model_ready else "Not trained", help="Checks models/loan_model.pkl.")
    with k4:
        st.metric("AI orchestration", "LangGraph", help="The project workflow is implemented in agents/banking_workflow.py.")

    st.markdown('<div class="section-kicker">Platform architecture</div>', unsafe_allow_html=True)
    st.markdown("## Integrated intelligence modules")
    st.caption("Navigate through the research lifecycle using the modules below.")

    cards = [
        ("01", "Banking Research & RAG", "Multi-format document ingestion, semantic retrieval, grounded question answering and supporting source inspection."),
        ("02", "Loan Risk Assessment", "Illustrative machine-learning prediction using customer financial attributes and a probability-based output."),
        ("03", "Fraud / Anomaly Screening", "Batch-level Isolation Forest screening to surface unusual application patterns for further investigation."),
        ("04", "Explainable Modelling", "Global feature-importance analysis and review of the latest loan assessment output."),
        ("05", "Agentic Review Workflow", "Sequential credit-risk, research and decision-support nodes orchestrated through LangGraph."),
        ("06", "Assessment & Audit Report", "Consolidated findings from available modules, with a downloadable report for academic review."),
    ]
    for row_start in (0, 3):
        cols = st.columns(3, gap="medium")
        for col, item in zip(cols, cards[row_start:row_start + 3]):
            number, title, description = item
            with col:
                st.markdown(
                    f'<div class="module-card"><div class="module-number">MODULE {number}</div>'
                    f'<h3>{title}</h3><p>{description}</p></div>',
                    unsafe_allow_html=True
                )

    st.markdown('<div class="section-kicker">Runtime diagnostics</div>', unsafe_allow_html=True)
    st.markdown("## Local component status")
    status_items = [
        ("FAISS vector index", rag_ready, "Saved index files or an active session database"),
        ("Loan prediction model", loan_model_ready, "models/loan_model.pkl"),
        ("Banking document directory", os.path.isdir(document_folder), document_folder),
        ("Agent workflow module", os.path.exists("agents/banking_workflow.py"), "agents/banking_workflow.py"),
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
                        st.markdown('<span class="status-pill">AVAILABLE</span>', unsafe_allow_html=True)
                    else:
                        st.markdown('<span class="status-pill off">CHECK SETUP</span>', unsafe_allow_html=True)

    st.info("Research integrity note: this is an academic proof of concept. Model outputs and anomaly flags are decision-support signals only; they are not validated lending decisions or proof of fraud. Use representative, lawfully governed data and independent validation before any operational use.")


# =====================================================
# 7. BANKING RESEARCH - MULTI-FORMAT RAG MODULE
# =====================================================

elif page == "Banking Research":

    display_header(
        "Banking Research Intelligence",
        "LangChain + Ollama + FAISS document intelligence"
    )

    DOCUMENT_FOLDER = "data/banking_documents"

    SUPPORTED_FILE_TYPES = [
        "pdf", "xlsx", "xls", "csv", "json",
        "png", "jpg", "jpeg", "txt", "docx"
    ]

    st.subheader("Upload Banking Research Documents")

    st.write(
        "Upload banking policies, RBI guidelines, research papers, "
        "Excel records, CSV files, JSON files, images, text files "
        "or Word documents."
    )

    uploaded_files = st.file_uploader(
        "Select banking documents",
        type=SUPPORTED_FILE_TYPES,
        accept_multiple_files=True,
        key="banking_research_uploader"
    )

    if uploaded_files:

        st.caption(f"{len(uploaded_files)} file(s) selected.")

        for uploaded_file in uploaded_files:
            st.write(f"📄 {uploaded_file.name}")

        if st.button(
            "Save Uploaded Documents",
            type="secondary",
            key="save_banking_documents"
        ):

            try:
                os.makedirs(DOCUMENT_FOLDER, exist_ok=True)
                saved_files = []

                for uploaded_file in uploaded_files:

                    # Use only the filename, not any client-supplied path.
                    safe_filename = os.path.basename(uploaded_file.name)
                    file_path = os.path.join(
                        DOCUMENT_FOLDER,
                        safe_filename
                    )

                    with open(file_path, "wb") as file:
                        file.write(uploaded_file.getbuffer())

                    saved_files.append(safe_filename)

                st.success(
                    f"{len(saved_files)} file(s) saved in "
                    f"{DOCUMENT_FOLDER}."
                )

                with st.expander("Saved file names"):
                    for filename in saved_files:
                        st.write(filename)

            except Exception as e:
                st.error(f"File upload error: {e}")

    st.divider()

    st.subheader("Build / Refresh Banking Knowledge Base")

    st.caption(
        "This processes every supported file currently stored in "
        "data/banking_documents and rebuilds the FAISS knowledge base."
    )

    if st.button(
        "Process Banking Documents",
        type="primary",
        key="process_banking_documents"
    ):

        try:
            from src.rag_engine import build_database

            with st.spinner(
                "Extracting document content, creating chunks "
                "and building the FAISS database..."
            ):
                # Keep the existing rag_engine contract:
                # build_database() should return the FAISS vector store.
                st.session_state.vector_db = build_database()

            st.success(
                "Banking knowledge base created successfully!"
            )

        except Exception as e:
            st.error(f"RAG processing error: {e}")

    st.divider()

    st.subheader("Ask Banking Research Questions")

    question = st.text_area(
        "Enter your question",
        placeholder=(
            "What are the major factors responsible "
            "for loan defaults?"
        ),
        height=100,
        key="banking_research_question"
    )

    if st.button(
        "Generate Research Answer",
        key="generate_research_answer"
    ):

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            try:
                from src.rag_engine import get_database, ask_question

                if st.session_state.vector_db is None:
                    st.session_state.vector_db = get_database()

                with st.spinner(
                    "Searching documents and generating answer..."
                ):
                    result = ask_question(
                        question,
                        st.session_state.vector_db
                    )

                st.subheader("AI Generated Answer")
                st.write(result.get("answer", "No answer was returned."))

                st.subheader("Supporting Documents")

                sources = result.get("sources", [])

                if not sources:
                    st.info(
                        "The answer function did not return source details. "
                        "Check ask_question() in rag_engine.py."
                    )

                for source_index, source in enumerate(sources, start=1):

                    # Support the existing source format and the metadata
                    # fields created by the multi-format document processor.
                    metadata = source.get("metadata", {})
                    if not isinstance(metadata, dict):
                        metadata = {}

                    document_name = (
                        source.get("document")
                        or source.get("source")
                        or metadata.get("source")
                        or "Unknown source"
                    )

                    page_number = source.get("page") or metadata.get("page")
                    sheet_name = source.get("sheet") or metadata.get("sheet")
                    row_number = source.get("row") or metadata.get("row")

                    location_details = []

                    if page_number is not None:
                        location_details.append(f"Page {page_number}")

                    if sheet_name:
                        location_details.append(f"Sheet: {sheet_name}")

                    if row_number is not None:
                        location_details.append(f"Row: {row_number}")

                    source_title = f"{source_index}. {os.path.basename(str(document_name))}"

                    if location_details:
                        source_title += " — " + ", ".join(location_details)

                    source_content = (
                        source.get("content")
                        or source.get("page_content")
                        or ""
                    )

                    with st.expander(source_title):
                        if source_content:
                            st.write(source_content)
                        else:
                            st.json(source)

            except Exception as e:
                st.error(f"Research error: {e}")


# =====================================================
# 8. LOAN RISK ASSESSMENT MODULE
# =====================================================

elif page == "Loan Risk Assessment":

    display_header(
        "Loan Default Risk Assessment",
        "Machine learning-based credit risk prediction"
    )

    if not os.path.exists("models/loan_model.pkl"):

        st.warning(
            "Loan model is not trained. "
            "Run: python -m src.loan_prediction"
        )

    else:

        st.subheader("Customer Financial Information")

        with st.form("loan_form"):

            col1, col2 = st.columns(2)

            with col1:

                income = st.number_input(
                    "Monthly Income",
                    min_value=1000,
                    max_value=1000000,
                    value=60000
                )

                loan_amount = st.number_input(
                    "Loan Amount",
                    min_value=1000,
                    max_value=10000000,
                    value=200000
                )

            with col2:

                credit_score = st.number_input(
                    "Credit Score",
                    min_value=300,
                    max_value=900,
                    value=720
                )

                previous_defaults = st.number_input(
                    "Previous Defaults",
                    min_value=0,
                    max_value=20,
                    value=0
                )

            submitted = st.form_submit_button(
                "Predict Loan Default Risk",
                type="primary"
            )

        if submitted:

            try:

                import joblib

                model = joblib.load(
                    "models/loan_model.pkl"
                )

                # Original model expects income in
                # the same units used during training.

                customer_data = pd.DataFrame(
                    [[
                        income,
                        loan_amount,
                        credit_score,
                        previous_defaults
                    ]],
                    columns=[
                        "income",
                        "loan_amount",
                        "credit_score",
                        "previous_defaults"
                    ]
                )

                prediction = model.predict(
                    customer_data
                )[0]

                probabilities = model.predict_proba(
                    customer_data
                )[0]

                default_probability = float(
                    probabilities[
                        list(model.classes_).index(1)
                    ]
                ) * 100

                risk_category = (
                    "HIGH" if prediction == 1
                    else "LOW"
                )

                st.session_state.loan_result = {
                    "income": income,
                    "loan_amount": loan_amount,
                    "credit_score": credit_score,
                    "previous_defaults": previous_defaults,
                    "probability": default_probability,
                    "risk": risk_category
                }

                st.subheader("Prediction Results")

                col1, col2 = st.columns(2)

                with col1:

                    st.metric(
                        "Default Probability",
                        f"{default_probability:.2f}%"
                    )

                with col2:

                    st.metric(
                        "Predicted Class",
                        risk_category
                    )

                st.progress(
                    min(
                        max(default_probability / 100, 0),
                        1
                    )
                )

                if prediction == 1:

                    st.error(
                        "The model predicts the default class."
                    )

                else:

                    st.success(
                        "The model predicts the non-default class."
                    )

                st.warning(
                    "Demonstration model only. Its training "
                    "dataset is synthetic and it must not be "
                    "used for actual lending decisions."
                )

            except Exception as e:

                st.error(f"Prediction error: {e}")


# =====================================================
# 9. FRAUD DETECTION MODULE
# =====================================================

elif page == "Fraud Detection":

    display_header(
        "Banking Fraud Detection",
        "Isolation Forest-based application anomaly detection"
    )

    st.info(
        "Upload a CSV containing multiple loan applications. "
        "The model identifies unusual patterns in the batch."
    )

    uploaded_csv = st.file_uploader(
        "Upload Loan Application CSV",
        type=["csv"]
    )

    if uploaded_csv:

        try:

            from src.fraud_detection import (
                detect_suspicious_applications
            )

            fraud_data = pd.read_csv(uploaded_csv)

            required_columns = [
                "loan_amount",
                "monthly_income",
                "previous_defaults"
            ]

            if not all(
                column in fraud_data.columns
                for column in required_columns
            ):

                st.error(
                    "CSV must contain: "
                    + ", ".join(required_columns)
                )

            elif len(fraud_data) < 5:

                st.warning(
                    "Upload at least 5 records for this "
                    "demonstration. A larger representative "
                    "dataset is strongly recommended."
                )

            else:

                st.subheader("Uploaded Applications")

                st.dataframe(
                    fraud_data.head(20),
                    use_container_width=True
                )

                if st.button(
                    "Detect Suspicious Applications",
                    type="primary"
                ):

                    numeric_data = fraud_data[
                        required_columns
                    ].apply(
                        pd.to_numeric,
                        errors="coerce"
                    )

                    if (
                        numeric_data.isna().any().any()
                        or not numeric_data.map(
                            lambda x: x == x
                        ).all().all()
                    ):

                        st.error(
                            "CSV contains invalid or missing "
                            "numeric values."
                        )

                    else:

                        results = detect_suspicious_applications(
                            numeric_data
                        )

                        st.session_state.fraud_result = results

                        st.subheader("Fraud Detection Results")

                        st.dataframe(
                            results,
                            use_container_width=True
                        )

                        anomaly_count = (
                            results["fraud_flag"]
                            == "Potential anomaly"
                        ).sum()

                        st.metric(
                            "Potential Anomalies",
                            int(anomaly_count)
                        )

                        st.warning(
                            "An anomaly is not proof of fraud. "
                            "All flagged cases require investigation."
                        )

        except Exception as e:

            st.error(f"Fraud detection error: {e}")

    else:

        st.caption(
            "Expected CSV columns: loan_amount, "
            "monthly_income, previous_defaults"
        )


# =====================================================
# 10. EXPLAINABILITY MODULE
# =====================================================

elif page == "Explainability":

    display_header(
        "Model Explainability",
        "Understand the important features influencing loan predictions"
    )

    if not os.path.exists("models/loan_model.pkl"):

        st.warning(
            "Please train the loan prediction model first."
        )

    else:

        try:

            from src.explainability import (
                explain_loan_prediction
            )

            importance = explain_loan_prediction()

            st.subheader("Feature Importance")

            st.dataframe(
                importance,
                use_container_width=True
            )

            st.bar_chart(
                importance.set_index("Feature")[
                    "Importance"
                ]
            )

            st.caption(
                "This chart shows global Random Forest "
                "feature importance, not individual prediction "
                "causality."
            )

            if st.session_state.loan_result:

                st.subheader(
                    "Latest Loan Prediction"
                )

                st.json(
                    st.session_state.loan_result
                )

            else:

                st.info(
                    "Run a loan prediction to view its "
                    "latest assessment here."
                )

        except Exception as e:

            st.error(f"Explainability error: {e}")


# =====================================================
# 11. LANGGRAPH AGENT WORKFLOW
# =====================================================

elif page == "Agent Workflow":

    display_header(
        "Agentic Banking Risk Workflow",
        "LangGraph-based research, credit risk and decision support"
    )

    st.info(
        "The workflow uses lightweight Python-based agents. "
        "It does not load additional language models."
    )

    st.subheader("Customer Information")

    with st.form("agent_form"):

        income = st.number_input(
            "Customer Income",
            min_value=1000,
            value=60000
        )

        loan_amount = st.number_input(
            "Loan Amount",
            min_value=1000,
            value=200000
        )

        credit_score = st.number_input(
            "Credit Score",
            min_value=300,
            max_value=900,
            value=720
        )

        submitted = st.form_submit_button(
            "Execute Agent Workflow",
            type="primary"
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

                    "final_report": ""

                })

            st.session_state.agent_result = result

            st.success(
                "Agent workflow completed!"
            )

            st.subheader("Credit Risk Agent")

            st.write(
                result["risk_result"]
            )

            st.subheader("Research Agent")

            st.write(
                result["research_result"]
            )

            st.subheader("Decision Support Agent")

            st.text(
                result["final_report"]
            )

        except Exception as e:

            st.error(
                f"Agent workflow error: {e}"
            )


# =====================================================
# 12. FINAL ASSESSMENT REPORT
# =====================================================

elif page == "Final Assessment Report":

    display_header(
        "Final Banking Assessment Report",
        "Consolidated AI-generated assessment for human review"
    )

    st.subheader("Assessment Summary")

    loan_result = st.session_state.loan_result

    fraud_result = st.session_state.fraud_result

    agent_result = st.session_state.agent_result

    if not any([
        loan_result,
        fraud_result is not None,
        agent_result
    ]):

        st.info(
            "Run at least one assessment module "
            "before generating a report."
        )

    else:

        report_parts = []

        report_parts.append(
            "BANKING RESEARCH AND RISK INTELLIGENCE REPORT"
        )

        report_parts.append(
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        )

        report_parts.append("=" * 55)

        if loan_result:

            report_parts.append(
                "\nLOAN RISK ASSESSMENT"
            )

            report_parts.append(
                f"Monthly Income: {loan_result['income']}"
            )

            report_parts.append(
                f"Loan Amount: {loan_result['loan_amount']}"
            )

            report_parts.append(
                f"Credit Score: {loan_result['credit_score']}"
            )

            report_parts.append(
                f"Previous Defaults: {loan_result['previous_defaults']}"
            )

            report_parts.append(
                f"Predicted Default Probability: "
                f"{loan_result['probability']:.2f}%"
            )

            report_parts.append(
                f"Predicted Class: {loan_result['risk']}"
            )

        if fraud_result is not None:

            report_parts.append(
                "\nFRAUD ANOMALY DETECTION"
            )

            anomaly_count = (
                fraud_result["fraud_flag"]
                == "Potential anomaly"
            ).sum()

            report_parts.append(
                f"Applications analyzed: {len(fraud_result)}"
            )

            report_parts.append(
                f"Potential anomalies: {anomaly_count}"
            )

        if agent_result:

            report_parts.append(
                "\nAGENT WORKFLOW"
            )

            report_parts.append(
                agent_result["final_report"]
            )

        report_parts.append(
            "\nIMPORTANT DISCLAIMER"
        )

        report_parts.append(
            "This is an academic demonstration. "
            "Predictions and anomaly flags are not "
            "validated banking decisions. Human review "
            "and independent verification are required."
        )

        final_report = "\n".join(report_parts)

        st.session_state.last_report = final_report

        st.text_area(
            "Generated Assessment",
            value=final_report,
            height=400
        )

        if st.button(
            "Save Assessment Report",
            type="primary"
        ):

            try:

                filename = save_report(
                    final_report
                )

                st.success(
                    f"Report saved successfully: {filename}"
                )

            except Exception as e:

                st.error(
                    f"Report saving error: {e}"
                )

        st.download_button(
            label="Download Assessment Report",
            data=final_report,
            file_name="banking_assessment_report.txt",
            mime="text/plain"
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
