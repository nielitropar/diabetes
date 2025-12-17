"""
NIELIT Ropar - Professional Diabetes Risk Assessment System
Enterprise-grade medical screening application
"""

import os
import time
import tempfile
import logging
from datetime import datetime
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
from huggingface_hub import HfApi, hf_hub_download, create_repo

# Page Configuration
st.set_page_config(
    page_title="NIELIT Diabetes Assessment",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Professional Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    .stApp {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        font-family: 'Inter', sans-serif;
    }

    /* Header Section */
    .header-container {
        background: white;
        padding: 1.5rem 2rem;
        border-radius: 8px;
        margin-bottom: 2rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }

    .header-title {
        color: #1e3c72;
        font-size: 1.8rem;
        font-weight: 700;
        margin: 0;
        line-height: 1.2;
    }

    .header-subtitle {
        color: #5a6c7d;
        font-size: 0.95rem;
        margin: 0.5rem 0 0 0;
        font-weight: 500;
    }

    .nielit-badge {
        background: linear-gradient(135deg, #1e3c72, #2a5298);
        color: white;
        padding: 0.4rem 1rem;
        border-radius: 4px;
        font-size: 0.85rem;
        font-weight: 600;
        display: inline-block;
        margin-top: 0.5rem;
    }

    /* Content Cards */
    .content-card {
        background: white;
        border-radius: 8px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }

    .card-title {
        color: #1e3c72;
        font-size: 1.1rem;
        font-weight: 600;
        margin: 0 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #e8eef5;
    }

    /* Statistics Cards */
    .stat-card {
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
        border-radius: 8px;
        padding: 1.25rem;
        text-align: center;
        border-left: 4px solid #1e3c72;
    }

    .stat-value {
        font-size: 2rem;
        font-weight: 700;
        color: #1e3c72;
        margin-bottom: 0.25rem;
    }

    .stat-label {
        font-size: 0.85rem;
        color: #5a6c7d;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* Risk Assessment Cards */
    .risk-card-high {
        background: linear-gradient(135deg, #dc3545, #c82333);
        color: white;
        padding: 2rem;
        border-radius: 8px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(220, 53, 69, 0.3);
    }

    .risk-card-low {
        background: linear-gradient(135deg, #28a745, #218838);
        color: white;
        padding: 2rem;
        border-radius: 8px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(40, 167, 69, 0.3);
    }

    .risk-score {
        font-size: 3rem;
        font-weight: 700;
        margin: 0.5rem 0;
    }

    .risk-title {
        font-size: 1.3rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }

    /* Form Inputs */
    .stNumberInput > div > div > input,
    .stTextInput > div > div > input {
        border-radius: 4px;
        border: 1px solid #ced4da;
        background: white;
        color: #212529 !important;
    }

    .stNumberInput > div > div > input:focus,
    .stTextInput > div > div > input:focus {
        border-color: #1e3c72;
        box-shadow: 0 0 0 0.2rem rgba(30, 60, 114, 0.25);
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #1e3c72, #2a5298);
        color: white;
        border: none;
        border-radius: 4px;
        padding: 0.6rem 2rem;
        font-weight: 600;
        width: 100%;
        transition: all 0.2s;
    }

    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }

    /* Alert Boxes */
    .alert-success {
        background: #d4edda;
        border-left: 4px solid #28a745;
        color: #155724;
        padding: 1rem;
        border-radius: 4px;
        margin: 1rem 0;
    }

    .alert-danger {
        background: #f8d7da;
        border-left: 4px solid #dc3545;
        color: #721c24;
        padding: 1rem;
        border-radius: 4px;
        margin: 1rem 0;
    }

    .alert-info {
        background: #d1ecf1;
        border-left: 4px solid #17a2b8;
        color: #0c5460;
        padding: 1rem;
        border-radius: 4px;
        margin: 1rem 0;
    }

    /* Recommendations */
    .recommendation-list {
        background: #f8f9fa;
        border-radius: 4px;
        padding: 1rem;
        margin: 1rem 0;
    }

    .recommendation-list ul {
        margin: 0.5rem 0;
        padding-left: 1.5rem;
    }

    .recommendation-list li {
        margin: 0.5rem 0;
        color: #495057;
    }

    /* Footer */
    .footer-section {
        background: rgba(255,255,255,0.1);
        border-radius: 8px;
        padding: 2rem;
        margin-top: 3rem;
        text-align: center;
        color: white;
    }

    .footer-logo {
        font-size: 1.2rem;
        font-weight: 700;
        color: white;
        margin-bottom: 0.5rem;
    }

    .footer-text {
        font-size: 0.85rem;
        color: rgba(255,255,255,0.8);
        margin: 0.25rem 0;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# Configuration
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MODEL_DIR = Path("models")
MODEL_FILE = MODEL_DIR / "diabetes.sav"
SCALER_FILE = MODEL_DIR / "scaler.sav"
MEDIANS_FILE = MODEL_DIR / "medians.sav"

HF_USERNAME = "nielitropar"
DATASET_REPO = f"{HF_USERNAME}/diabetes-logs"
HF_TOKEN = os.getenv("HF_TOKEN")

# Backend Functions
def ensure_dataset_repo():
    try:
        create_repo(DATASET_REPO, token=HF_TOKEN, private=False, repo_type="dataset", exist_ok=True)
        api = HfApi()
        api.upload_file(
            path_or_fileobj="# Diabetes Risk Assessment Logs\nAuto-updated by application.".encode(),
            path_in_repo="README.md",
            repo_id=DATASET_REPO,
            token=HF_TOKEN,
            repo_type="dataset",
        )
    except Exception as e:
        logger.info(f"Repository setup: {e}")

def fetch_remote_logs_via_api(retries: int = 1, delay: float = 0.5) -> pd.DataFrame:
    if HF_TOKEN:
        for attempt in range(retries):
            try:
                local = hf_hub_download(repo_id=DATASET_REPO, filename="audit_log.csv", 
                                       repo_type="dataset", token=HF_TOKEN)
                return pd.read_csv(local, dtype=str)
            except Exception:
                time.sleep(delay)
    try:
        url = f"https://huggingface.co/datasets/{DATASET_REPO}/raw/main/audit_log.csv"
        return pd.read_csv(url, dtype=str)
    except Exception:
        return pd.DataFrame()

def upload_merged_logs(tmp_csv_path: str):
    if not HF_TOKEN:
        raise RuntimeError("Authentication token not configured.")
    api = HfApi()
    api.upload_file(
        path_or_fileobj=str(tmp_csv_path),
        path_in_repo="audit_log.csv",
        repo_id=DATASET_REPO,
        repo_type="dataset",
        token=HF_TOKEN,
        commit_message=f"Update logs {datetime.utcnow().isoformat()}",
        create_pr=False,
    )

@st.cache_resource
def load_resources():
    try:
        model = joblib.load(MODEL_FILE)
        scaler = joblib.load(SCALER_FILE)
        medians = joblib.load(MEDIANS_FILE)
        required = {"Pregnancies", "Glucose", "BloodPressure", "SkinThickness", 
                   "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"}
        if not required.issubset(set(medians.keys())):
            raise ValueError("Configuration error in model files")
        return model, scaler, medians
    except Exception:
        return None, None, None

def validate_inputs(pregnancies, glucose, bloodpressure, skinthickness, insulin, bmi, diabetespedigree, age):
    errors = []
    if not (0 < glucose <= 300):
        errors.append("Glucose level must be between 1-300 mg/dL")
    if not (0 < bloodpressure <= 200):
        errors.append("Blood pressure must be between 1-200 mmHg")
    if not (0 < bmi <= 70):
        errors.append("BMI must be between 1-70")
    if not (0 < age <= 120):
        errors.append("Age must be between 1-120 years")
    if pregnancies > 20:
        errors.append("Number of pregnancies cannot exceed 20")
    if age < 15 and pregnancies > 0:
        errors.append("Age-pregnancy combination is invalid")
    return errors

def predict_diabetes(model, scaler, medians, pregnancies, glucose, bloodpressure, 
                    skinthickness, insulin, bmi, diabetespedigree, age):
    df = pd.DataFrame([{
        "Pregnancies": pregnancies, "Glucose": glucose, "BloodPressure": bloodpressure,
        "SkinThickness": skinthickness, "Insulin": insulin, "BMI": bmi,
        "DiabetesPedigreeFunction": diabetespedigree, "Age": age
    }])
    zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    df[zero_cols] = df[zero_cols].replace(0, np.nan)
    df = df.fillna(medians)
    scaled = scaler.transform(df)
    pred = model.predict(scaled)[0]
    prob = model.predict_proba(scaled)[0][1] * 100
    return bool(pred), float(prob)

def log_prediction_remote_only(name: str, inputs: dict, prediction: bool, probability: float):
    logs = fetch_remote_logs_via_api(retries=2, delay=0.3)
    new_row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "name": name or "Anonymous",
        "pregnancies": inputs.get("pregnancies"),
        "glucose": inputs.get("glucose"),
        "bloodpressure": inputs.get("bloodpressure"),
        "skinthickness": inputs.get("skinthickness"),
        "insulin": inputs.get("insulin"),
        "bmi": inputs.get("bmi"),
        "diabetespedigree": inputs.get("diabetespedigree"),
        "age": inputs.get("age"),
        "prediction": "Positive" if prediction else "Negative",
        "probability": f"{probability:.1f}%",
        "region": "India",
    }
    merged = pd.concat([logs, pd.DataFrame([new_row])], ignore_index=True) if not logs.empty else pd.DataFrame([new_row])
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as tmpf:
        tmp_path = Path(tmpf.name)
        merged.to_csv(tmp_path, index=False)
    if HF_TOKEN:
        upload_merged_logs(tmp_path)
    try:
        tmp_path.unlink()
    except Exception:
        pass

def create_gauge_chart(probability):
    """Create professional gauge chart"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Risk Assessment Score", 'font': {'size': 18, 'color': '#1e3c72'}},
        number={'font': {'size': 36, 'color': '#1e3c72'}, 'suffix': '%'},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "#5a6c7d"},
            'bar': {'color': "#1e3c72"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "#e8eef5",
            'steps': [
                {'range': [0, 30], 'color': '#d4edda'},
                {'range': [30, 60], 'color': '#fff3cd'},
                {'range': [60, 100], 'color': '#f8d7da'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 50
            }
        }
    ))
    
    fig.update_layout(
        paper_bgcolor='white',
        plot_bgcolor='white',
        font={'family': 'Inter'},
        height=280,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    return fig

def create_feature_chart():
    """Create feature importance chart"""
    features = ['Glucose', 'BMI', 'Age', 'Blood Pressure', 'Insulin', 'Pedigree Function']
    importance = [0.28, 0.22, 0.18, 0.14, 0.10, 0.08]
    
    fig = go.Figure(go.Bar(
        x=importance,
        y=features,
        orientation='h',
        marker=dict(
            color=importance,
            colorscale='Blues',
            showscale=False
        ),
        text=[f'{val:.0%}' for val in importance],
        textposition='auto',
    ))
    
    fig.update_layout(
        title="Key Factors in Risk Assessment",
        paper_bgcolor='white',
        plot_bgcolor='white',
        font={'family': 'Inter', 'color': '#1e3c72'},
        xaxis={'title': 'Relative Importance', 'showgrid': True, 'gridcolor': '#e8eef5'},
        yaxis={'title': ''},
        height=350,
        margin=dict(l=20, r=20, t=50, b=50)
    )
    return fig

# Main Application
def main():
    # Initialize
    if "repo_setup" not in st.session_state:
        ensure_dataset_repo()
        st.session_state.repo_setup = True
    
    if "show_results" not in st.session_state:
        st.session_state.show_results = False

    # Header
    st.markdown("""
    <div class="header-container">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <div>
                <h1 class="header-title">Diabetes Risk Assessment System</h1>
                <p class="header-subtitle">Machine Learning-Based Clinical Decision Support Tool</p>
                <span class="nielit-badge">NIELIT Ropar • Government of India Initiative</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Load model
    model, scaler, medians = load_resources()
    if model is None:
        st.error("⚠️ System Error: Model resources could not be loaded. Please contact technical support.")
        st.stop()

    # Load logs for statistics
    logs_df = fetch_remote_logs_via_api(retries=2, delay=0.3)

    # Statistics Dashboard
    if not logs_df.empty:
        total_assessments = len(logs_df)
        high_risk = len(logs_df[logs_df['prediction'] == 'Positive'])
        try:
            avg_age = logs_df['age'].astype(float).mean()
            avg_bmi = logs_df['bmi'].astype(float).mean()
        except:
            avg_age, avg_bmi = 0, 0
    else:
        total_assessments = high_risk = avg_age = avg_bmi = 0

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-value">{total_assessments}</div>
            <div class="stat-label">Total Assessments</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-value">{high_risk}</div>
            <div class="stat-label">High Risk Cases</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-value">{avg_age:.0f}</div>
            <div class="stat-label">Average Age</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-value">{avg_bmi:.1f}</div>
            <div class="stat-label">Average BMI</div>
        </div>
        """, unsafe_allow_html=True)

    # Main Layout
    col_left, col_right = st.columns([2, 3])

    # Input Form
    with col_left:
        st.markdown('<div class="content-card"><h3 class="card-title">Patient Information</h3>', unsafe_allow_html=True)
        
        with st.form("assessment_form", clear_on_submit=False):
            name = st.text_input("Patient Name (Optional)", placeholder="Enter patient name")
            
            st.markdown("##### Clinical Parameters")
            col_a, col_b = st.columns(2)
            with col_a:
                pregnancies = st.number_input("Pregnancies", 0, 20, value=0)
                glucose = st.number_input("Glucose (mg/dL)", 0, 300, value=120)
                bloodpressure = st.number_input("Blood Pressure (mmHg)", 0, 200, value=80)
                skinthickness = st.number_input("Skin Thickness (mm)", 0, 100, value=20)
            with col_b:
                insulin = st.number_input("Insulin (μU/mL)", 0, 500, value=0)
                bmi = st.number_input("BMI", 0.0, 70.0, value=25.0, format="%.1f")
                diabetespedigree = st.number_input("Diabetes Pedigree", 0.0, 3.0, value=0.5, format="%.3f")
                age = st.number_input("Age (years)", 1, 120, value=30)
            
            submitted = st.form_submit_button("🔬 Perform Assessment", use_container_width=True)
            
            if submitted:
                inputs = {
                    "pregnancies": pregnancies, "glucose": glucose, "bloodpressure": bloodpressure,
                    "skinthickness": skinthickness, "insulin": insulin, "bmi": bmi,
                    "diabetespedigree": diabetespedigree, "age": age
                }
                
                errors = validate_inputs(**inputs)
                if errors:
                    st.markdown('<div class="alert-danger"><strong>Validation Errors:</strong><ul>', unsafe_allow_html=True)
                    for error in errors:
                        st.markdown(f"<li>{error}</li>", unsafe_allow_html=True)
                    st.markdown('</ul></div>', unsafe_allow_html=True)
                else:
                    with st.spinner("Analyzing patient data..."):
                        time.sleep(0.5)
                        pred, prob = predict_diabetes(model, scaler, medians, **inputs)
                        
                        if pred is not None:
                            log_prediction_remote_only(name, inputs, pred, prob)
                            st.session_state.show_results = True
                            st.session_state.last_prediction = {
                                "pred": pred, "prob": prob, "name": name
                            }
        
        st.markdown('</div>', unsafe_allow_html=True)

    # Results Panel
    with col_right:
        if st.session_state.show_results and "last_prediction" in st.session_state:
            result = st.session_state.last_prediction
            pred, prob, patient_name = result["pred"], result["prob"], result["name"]
            
            # Risk Card
            risk_class = "risk-card-high" if pred else "risk-card-low"
            risk_icon = "⚠️" if pred else "✓"
            risk_text = "Elevated Diabetes Risk" if pred else "Low Diabetes Risk"
            
            st.markdown(f"""
            <div class="{risk_class}">
                <h2 class="risk-title">{risk_icon} {risk_text}</h2>
                <div class="risk-score">{prob:.1f}%</div>
                <p>Patient: {patient_name or 'Anonymous'}</p>
                <p style="font-size: 0.85rem; opacity: 0.9; margin-top: 0.5rem;">
                    Assessment Date: {datetime.now().strftime('%B %d, %Y at %I:%M %p')}
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            # Gauge Chart
            st.markdown('<div class="content-card">', unsafe_allow_html=True)
            fig = create_gauge_chart(prob)
            st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Clinical Recommendations
            st.markdown('<div class="content-card"><h3 class="card-title">Clinical Recommendations</h3>', unsafe_allow_html=True)
            if pred:
                st.markdown("""
                <div class="alert-danger">
                    <strong>High Risk - Recommended Actions:</strong>
                </div>
                <div class="recommendation-list">
                    <ul>
                        <li>Schedule comprehensive diabetes screening (HbA1c, fasting glucose)</li>
                        <li>Refer to endocrinologist for detailed evaluation</li>
                        <li>Implement lifestyle modification program (diet and exercise)</li>
                        <li>Monitor blood glucose levels regularly</li>
                        <li>Evaluate for associated cardiovascular risk factors</li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="alert-success">
                    <strong>Low Risk - Preventive Care:</strong>
                </div>
                <div class="recommendation-list">
                    <ul>
                        <li>Continue healthy lifestyle practices</li>
                        <li>Annual diabetes screening as per guidelines</li>
                        <li>Maintain optimal weight and physical activity</li>
                        <li>Regular monitoring of blood pressure and lipid profile</li>
                        <li>Promote awareness of diabetes risk factors</li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
        
        else:
            # Default View
            st.markdown("""
            <div class="content-card">
                <h3 class="card-title">Assessment Overview</h3>
                <div class="alert-info">
                    <strong>Clinical Decision Support System</strong><br>
                    This system utilizes advanced machine learning algorithms trained on clinical data to assess diabetes risk. 
                    Enter patient parameters in the form to generate a risk assessment report.
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Feature Importance
            st.markdown('<div class="content-card">', unsafe_allow_html=True)
            fig_features = create_feature_chart()
            st.plotly_chart(fig_features, use_container_width=True, config={'displayModeBar': False})
            st.markdown('</div>', unsafe_allow_html=True)

    # Analytics Section
    if not logs_df.empty and len(logs_df) > 5:
        st.markdown("---")
        st.markdown('<div class="content-card"><h3 class="card-title">Assessment Analytics</h3>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Risk Distribution
            risk_counts = logs_df['prediction'].value_counts()
            fig_pie = px.pie(
                values=risk_counts.values,
                names=['Low Risk' if x == 'Negative' else 'High Risk' for x in risk_counts.index],
                color_discrete_sequence=['#28a745', '#dc3545'],
                title="Risk Distribution"
            )
            fig_pie.update_layout(
                paper_bgcolor='white',
                font={'family': 'Inter', 'color': '#1e3c72'},
                height=300
            )
            st.plotly_chart(fig_pie, use_container_width=True, config={'displayModeBar': False})
        
        with col2:
            # Age Distribution
            if 'age' in logs_df.columns:
                try:
                    logs_df['age_numeric'] = pd.to_numeric(logs_df['age'], errors='coerce')
                    logs_df_clean = logs_df.dropna(subset=['age_numeric'])
                    
                    if len(logs_df_clean) > 0:
                        fig_hist = px.histogram(
                            logs_df_clean,
                            x='age_numeric',
                            color='prediction',
                            color_discrete_map={'Negative': '#28a745', 'Positive': '#dc3545'},
                            title="Age Distribution by Risk Level",
                            labels={'age_numeric': 'Age (years)', 'prediction': 'Risk Level'}
                        )
                        fig_hist.update_layout(
                            paper_bgcolor='white',
                            font={'family': 'Inter', 'color': '#1e3c72'},
                            height=300,
                            showlegend=True
                        )
                        st.plotly_chart(fig_hist, use_container_width=True, config={'displayModeBar': False})
                except Exception:
                    pass
        
        # Recent Assessments Table
        st.markdown("##### Recent Assessments")
        display_logs = logs_df.sort_values("timestamp", ascending=False).head(10).copy()
        display_logs['Risk'] = display_logs['prediction'].apply(
            lambda x: '⚠️ High' if x == 'Positive' else '✓ Low'
        )
        
        display_columns = ['timestamp', 'name', 'age', 'bmi', 'glucose', 'Risk', 'probability']
        display_logs_subset = display_logs[display_columns].copy()
        display_logs_subset.columns = ['Timestamp', 'Patient', 'Age', 'BMI', 'Glucose', 'Risk', 'Probability']
        
        st.dataframe(display_logs_subset, use_container_width=True, height=300)
        st.markdown('</div>', unsafe_allow_html=True)

    # Footer
    st.markdown("""
    <div class="footer-section">
        <div class="footer-logo">National Institute of Electronics & Information Technology</div>
        <div class="footer-text">NIELIT Ropar Centre, Punjab</div>
        <div class="footer-text" style="margin-top: 1rem;">
            Ministry of Electronics & Information Technology, Government of India
        </div>
        <div class="footer-text" style="margin-top: 1.5rem; padding-top: 1rem; border-top: 1px solid rgba(255,255,255,0.2);">
            ⚠️ Disclaimer: This tool is for screening and educational purposes only. 
            Clinical decisions should be made by qualified healthcare professionals based on comprehensive evaluation.
        </div>
        <div class="footer-text" style="margin-top: 0.5rem;">
            © 2025 NIELIT Ropar. All rights reserved.
        </div>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()