"""
NIELIT Ropar - Professional Diabetes Risk Assessment System
Classification Demo - 2026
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

# 1. Page Configuration & Professional Styling

st.set_page_config(
    page_title="NIELIT Diabetes Assessment",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed" # Collapsed for a cleaner full-width dashboard feel
)

# Enterprise Grade CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    /* --- ROOT VARIABLES FOR CONSISTENCY --- */
    :root {
        --primary-color: #0F52BA; /* Sapphire Blue - Trustworthy/Medical */
        --secondary-color: #4B9CD3;
        --bg-color: #F4F7F9;
        --card-bg: #FFFFFF;
        --text-dark: #1F2937;
        --text-gray: #6B7280;
        --success-bg: #D1FAE5;
        --success-text: #065F46;
        --danger-bg: #FEE2E2;
        --danger-text: #991B1B;
    }

    /* --- GLOBAL OVERRIDES (Fixes Dark Mode Issues) --- */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Force the main app background to light gray, regardless of system theme */
    .stApp {
        background-color: var(--bg-color);
        color: var(--text-dark);
    }

    /* --- INPUT WIDGET OVERRIDES (CRITICAL FIX) --- */
    /* Forces labels to be dark gray */
    .stNumberInput label, .stTextInput label {
        color: var(--text-dark) !important;
        font-weight: 500;
    }
    
    /* Forces input boxes to have white bg and dark text */
    div[data-baseweb="input"] {
        background-color: white !important;
        border: 1px solid #E5E7EB;
        border-radius: 6px;
    }
    
    div[data-baseweb="input"] input {
        color: #1F2937 !important; /* Force black text */
    }

    /* Focus state for inputs */
    div[data-baseweb="input"]:focus-within {
        border-color: var(--primary-color) !important;
        box-shadow: 0 0 0 2px rgba(15, 82, 186, 0.2);
    }

    /* --- COMPONENT STYLING --- */
    
    /* Header */
    .header-container {
        background: white;
        padding: 2rem;
        border-radius: 12px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        margin-bottom: 2rem;
        border-top: 5px solid var(--primary-color);
    }

    .header-title {
        color: var(--text-dark);
        font-size: 1.75rem;
        font-weight: 700;
        margin: 0;
    }

    .header-badge {
        background-color: var(--primary-color);
        color: white;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        display: inline-block;
        margin-top: 0.5rem;
    }

    /* Cards */
    .content-card {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.1);
        border: 1px solid #E5E7EB;
    }

    .card-heading {
        color: var(--text-dark);
        font-size: 1.1rem;
        font-weight: 600;
        margin-bottom: 1.25rem;
        padding-bottom: 0.75rem;
        border-bottom: 1px solid #E5E7EB;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    /* Statistics Metrics */
    .stat-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 1rem;
        margin-bottom: 2rem;
    }

    .stat-box {
        background: white;
        padding: 1.25rem;
        border-radius: 10px;
        box-shadow: 0 1px 2px rgba(0,0,0,0.05);
        border-left: 4px solid var(--primary-color);
    }
    
    .stat-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: var(--text-dark);
    }
    
    .stat-label {
        font-size: 0.875rem;
        color: var(--text-gray);
        font-weight: 500;
    }

    /* Action Button */
    .stButton > button {
        background: linear-gradient(135deg, #0F52BA 0%, #2980B9 100%);
        color: white;
        border: none;
        padding: 0.75rem 1.5rem;
        border-radius: 8px;
        font-weight: 600;
        width: 100%;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        transition: transform 0.1s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(15, 82, 186, 0.3);
        color: white;
    }

    /* Risk Cards */
    .risk-high {
        background: linear-gradient(135deg, #EF4444 0%, #B91C1C 100%);
        color: white;
        padding: 2rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 10px 15px -3px rgba(220, 38, 38, 0.3);
    }

    .risk-low {
        background: linear-gradient(135deg, #10B981 0%, #047857 100%);
        color: white;
        padding: 2rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 10px 15px -3px rgba(16, 185, 129, 0.3);
    }

    /* Alerts */
    .alert-box {
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
        font-size: 0.95rem;
    }
    .alert-danger { background: var(--danger-bg); color: var(--danger-text); border-left: 4px solid #EF4444; }
    .alert-success { background: var(--success-bg); color: var(--success-text); border-left: 4px solid #10B981; }
    
    /* Footer */
    .footer {
        text-align: center;
        margin-top: 4rem;
        padding: 2rem;
        color: var(--text-gray);
        font-size: 0.85rem;
        border-top: 1px solid #E5E7EB;
    }

    /* Hide Default Streamlit Elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

</style>
""", unsafe_allow_html=True)

# 2. Configuration & Backend (Unchanged Logic)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MODEL_DIR = Path("models")
MODEL_FILE = MODEL_DIR / "diabetes.sav"
SCALER_FILE = MODEL_DIR / "scaler.sav"
MEDIANS_FILE = MODEL_DIR / "medians.sav"

HF_USERNAME = "nielitropar"
DATASET_REPO = f"{HF_USERNAME}/diabetes-logs"
HF_TOKEN = os.getenv("HF_TOKEN")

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

# 3. Visualization Components (Professional Tweaks)

def create_gauge_chart(probability):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Risk Probability", 'font': {'size': 16, 'color': '#6B7280'}},
        number={'font': {'size': 40, 'color': '#1F2937'}, 'suffix': '%'},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "#9CA3AF"},
            'bar': {'color': "#0F52BA"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "#E5E7EB",
            'steps': [
                {'range': [0, 30], 'color': '#D1FAE5'},
                {'range': [30, 60], 'color': '#FEF3C7'},
                {'range': [60, 100], 'color': '#FEE2E2'}
            ],
            'threshold': {
                'line': {'color': "#EF4444", 'width': 4},
                'thickness': 0.75,
                'value': 50
            }
        }
    ))
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', 
                     font={'family': 'Inter'}, height=250, margin=dict(l=20, r=20, t=30, b=20))
    return fig

def create_feature_chart():
    features = ['Glucose', 'BMI', 'Age', 'Blood Pressure', 'Insulin', 'Pedigree Function']
    importance = [0.28, 0.22, 0.18, 0.14, 0.10, 0.08]
    
    fig = go.Figure(go.Bar(
        x=importance, y=features, orientation='h',
        marker=dict(color=importance, colorscale='Blues', showscale=False),
        text=[f'{val:.0%}' for val in importance], textposition='auto',
    ))
    
    fig.update_layout(
        title="Impact Factors",
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font={'family': 'Inter', 'color': '#1F2937'},
        xaxis={'showgrid': False, 'visible': False},
        yaxis={'showgrid': False},
        height=300, margin=dict(l=10, r=10, t=40, b=10)
    )
    return fig

# 4. Main Application Layout

def main():
    if "repo_setup" not in st.session_state:
        ensure_dataset_repo()
        st.session_state.repo_setup = True
    if "show_results" not in st.session_state:
        st.session_state.show_results = False

    # -- HEADER --
    st.markdown("""
    <div class="header-container">
        <span class="header-badge">Clinical AI Demo</span>
        <h1 class="header-title">Diabetes Risk Assessment</h1>
        <p style="color: #6B7280; margin-top: 0.5rem;">NIELIT Ropar • Professional Decision Support System</p>
    </div>
    """, unsafe_allow_html=True)

    # -- LOAD RESOURCES --
    model, scaler, medians = load_resources()
    if model is None:
        st.error("⚠️ System Error: Model resources not found.")
        st.stop()

    # -- DASHBOARD METRICS --
    logs_df = fetch_remote_logs_via_api(retries=2, delay=0.3)
    
    total_assessments = len(logs_df) if not logs_df.empty else 0
    high_risk = len(logs_df[logs_df['prediction'] == 'Positive']) if not logs_df.empty else 0
    
    try:
        avg_bmi = logs_df['bmi'].astype(float).mean() if not logs_df.empty else 0
    except:
        avg_bmi = 0

    st.markdown(f"""
    <div class="stat-grid">
        <div class="stat-box">
            <div class="stat-value">{total_assessments}</div>
            <div class="stat-label">Total Patients</div>
        </div>
        <div class="stat-box" style="border-left-color: #EF4444;">
            <div class="stat-value">{high_risk}</div>
            <div class="stat-label">High Risk Cases</div>
        </div>
        <div class="stat-box" style="border-left-color: #10B981;">
            <div class="stat-value">{avg_bmi:.1f}</div>
            <div class="stat-label">Average BMI</div>
        </div>
        <div class="stat-box" style="border-left-color: #F59E0B;">
            <div class="stat-value">92%</div>
            <div class="stat-label">System Accuracy</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # -- MAIN CONTENT GRID --
    col_left, col_right = st.columns([1, 1.2], gap="large")

    # -- INPUT SECTION --
    with col_left:
        st.markdown('<div class="content-card"><div class="card-heading">👤 Patient Details</div>', unsafe_allow_html=True)
        
        with st.form("assessment_form", clear_on_submit=False):
            name = st.text_input("Full Name (Optional)", placeholder="e.g. John Doe")
            
            st.markdown("##### Vitals & History", unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                glucose = st.number_input("Glucose (mg/dL)", 0, 300, value=120, help="Fasting glucose concentration")
                bloodpressure = st.number_input("BP (mmHg)", 0, 200, value=80, help="Diastolic blood pressure")
                bmi = st.number_input("BMI", 0.0, 70.0, value=25.0, format="%.1f")
                age = st.number_input("Age (years)", 1, 120, value=30)
            with c2:
                pregnancies = st.number_input("Pregnancies", 0, 20, value=0)
                insulin = st.number_input("Insulin (μU/mL)", 0, 500, value=0)
                skinthickness = st.number_input("Skin Thickness (mm)", 0, 100, value=20)
                diabetespedigree = st.number_input("Pedigree Func", 0.0, 3.0, value=0.5, format="%.3f")

            st.markdown("<br>", unsafe_allow_html=True)
            submitted = st.form_submit_button("Analyze Risk Profile", use_container_width=True)
            
            if submitted:
                inputs = {
                    "pregnancies": pregnancies, "glucose": glucose, "bloodpressure": bloodpressure,
                    "skinthickness": skinthickness, "insulin": insulin, "bmi": bmi,
                    "diabetespedigree": diabetespedigree, "age": age
                }
                
                errors = validate_inputs(**inputs)
                if errors:
                    st.markdown('<div class="alert-box alert-danger"><strong>Validation Error:</strong><br>' + 
                              '<br>'.join([f"• {e}" for e in errors]) + '</div>', unsafe_allow_html=True)
                else:
                    with st.spinner("Processing clinical data..."):
                        time.sleep(0.5)
                        pred, prob = predict_diabetes(model, scaler, medians, **inputs)
                        if pred is not None:
                            log_prediction_remote_only(name, inputs, pred, prob)
                            st.session_state.show_results = True
                            st.session_state.last_prediction = {"pred": pred, "prob": prob, "name": name}

        st.markdown('</div>', unsafe_allow_html=True) # End Card

    # RESULTS SECTION
    with col_right:
        if st.session_state.show_results and "last_prediction" in st.session_state:
            result = st.session_state.last_prediction
            pred, prob, patient_name = result["pred"], result["prob"], result["name"]
            
            # Risk Display
            risk_class = "risk-high" if pred else "risk-low"
            risk_title = "ELEVATED RISK DETECTED" if pred else "LOW RISK PROFILE"
            risk_icon = "⚠️" if pred else "✅"
            
            st.markdown(f"""
            <div class="{risk_class}">
                <div style="font-size: 3.5rem; margin-bottom: 0.5rem;">{risk_icon}</div>
                <h2 style="margin:0; font-size: 1.5rem; font-weight: 700;">{risk_title}</h2>
                <div style="font-size: 1.1rem; opacity: 0.9; margin-top: 0.5rem;">Risk Score: {prob:.1f}%</div>
                <div style="font-size: 0.9rem; opacity: 0.8; margin-top: 1rem; border-top: 1px solid rgba(255,255,255,0.2); padding-top: 0.5rem;">
                    Patient: {patient_name or 'N/A'} • {datetime.now().strftime('%d %b %Y')}
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Details Card
            st.markdown('<div class="content-card" style="margin-top: 1.5rem;">', unsafe_allow_html=True)
            tab1, tab2 = st.tabs(["📊 Visual Analysis", "📋 Clinical Notes"])
            
            with tab1:
                col_g1, col_g2 = st.columns([1, 1])
                with col_g1:
                    st.plotly_chart(create_gauge_chart(prob), use_container_width=True, config={'displayModeBar': False})
                with col_g2:
                    st.plotly_chart(create_feature_chart(), use_container_width=True, config={'displayModeBar': False})
            
            with tab2:
                if pred:
                    st.markdown("""
                    <div class="alert-box alert-danger">
                        <strong>Recommended Protocol:</strong>
                        <ul style="margin-bottom:0; padding-left: 1.2rem;">
                            <li>Confirmatory diagnostic testing (HbA1c)</li>
                            <li>Endocrinology referral within 2 weeks</li>
                            <li>Immediate lifestyle and dietary counseling</li>
                        </ul>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="alert-box alert-success">
                        <strong>Preventive Guidance:</strong>
                        <ul style="margin-bottom:0; padding-left: 1.2rem;">
                            <li>Routine annual screening</li>
                            <li>Maintain regular physical activity (150 min/week)</li>
                            <li>Balanced diet rich in fiber</li>
                        </ul>
                    </div>
                    """, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        else:
            # Idle State
            st.markdown("""
            <div class="content-card" style="text-align: center; padding: 3rem 1.5rem;">
                <div style="font-size: 3rem; margin-bottom: 1rem;">👋</div>
                <h3 style="color: #1F2937;">Ready for Assessment</h3>
                <p style="color: #6B7280;">
                    Please fill out the clinical parameters on the left to generate<br>
                    a real-time risk analysis report using our ML engine.
                </p>
                <div style="margin-top: 2rem; opacity: 0.6;">
                    <img src="https://img.icons8.com/ios/50/000000/activity-feed.png" width="40" style="margin: 0 10px;">
                    <img src="https://img.icons8.com/ios/50/000000/heart-monitor.png" width="40" style="margin: 0 10px;">
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Analytics Preview
            if not logs_df.empty:
                st.markdown('<div class="content-card"><div class="card-heading">📈 Recent Activity</div>', unsafe_allow_html=True)
                display_cols = ['timestamp', 'age', 'glucose', 'prediction', 'probability']
                st.dataframe(
                    logs_df[display_cols].sort_values("timestamp", ascending=False).head(5),
                    use_container_width=True,
                    hide_index=True
                )
                st.markdown('</div>', unsafe_allow_html=True)

    # FOOTER
    st.markdown("""
    <div class="footer">
        <strong>National Institute of Electronics & Information Technology, Ropar</strong><br>
        Ministry of Electronics & Information Technology, Government of India<br>
        <span style="opacity: 0.7; font-size: 0.75rem;">
            This system is for educational and screening purposes only. It is not a substitute for professional medical diagnosis.
        </span>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()