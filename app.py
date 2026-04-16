# HOW TO RUN:
# 1. pip install -r requirements.txt
# 2. streamlit run app.py

import streamlit as st
import os
import pandas as pd
import json

from modules.data_loader import get_cmu_keystroke_data, get_cert_simulated_data
from modules.keystroke_model import train_ocsvm_models
from modules.log_model import train_isolation_forest
from modules.fusion import fuse_features
from modules.ensemble_model import train_ensemble_models
from modules.evaluator import get_metrics

# Ensure directories exist
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("logs", exist_ok=True)

st.set_page_config(page_title="ForensiTrust Dashboard", page_icon="🛡️", layout="wide")

st.title("🛡️ ForensiTrust: Insider Threat Detection")
st.markdown("A Cross-Modal Insider Threat Detection system that fuses Behavioral Biometrics and Enterprise Log Analytics.")

# Try to load previous metrics to display
total_users = "N/A"
insiders_detected = "N/A"
f2_score = "N/A"
auc_roc = "N/A"

data_file = "data/cert_simulated.csv"
if os.path.exists(data_file):
    try:
        df = pd.read_csv(data_file)
        total_users = str(len(df))
    except Exception:
        pass

eval_file = "logs/pipeline_log.json"
if os.path.exists(eval_file):
    try:
        with open(eval_file, "r") as f:
            logs = json.load(f)
            if isinstance(logs, list) and len(logs) > 0:
                last_log = logs[-1]
                f2_score = f"{last_log.get('f2_score', 0):.4f}"
                auc_roc = f"{last_log.get('auc_roc', 0):.4f}"
                insiders_detected = str(last_log.get('threats_detected', 'N/A'))
    except Exception:
        pass

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Users", total_users)
col2.metric("Insider Threats Detected", insiders_detected)
col3.metric("F2-Score", f2_score)
col4.metric("AUC-ROC", auc_roc)

st.divider()

if st.button("🚀 Run Full Pipeline", use_container_width=True):
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    status_text.info("Step 1/5: Loading Datasets...")
    cmu_df = get_cmu_keystroke_data("data")
    cert_df = get_cert_simulated_data("data")
    progress_bar.progress(20)
    
    status_text.info("Step 2/5: Training Keystroke Models (OC-SVM)...")
    train_ocsvm_models(cmu_df, "models")
    progress_bar.progress(40)
    
    status_text.info("Step 3/5: Training Log Models (Isolation Forest)...")
    train_isolation_forest(cert_df, "models")
    progress_bar.progress(60)
    
    status_text.info("Step 4/5: Cross-Modal Feature Fusion...")
    fused_df = fuse_features(str(cert_df['user_id'].tolist()), cmu_df, cert_df, "models")
    progress_bar.progress(80)
    
    status_text.info("Step 5/5: Ensemble Training & Evaluation...")
    best_tau = train_ensemble_models(fused_df, "models")
    metrics = get_metrics(fused_df, "models", best_tau)
    
    # Save log
    import datetime
    log_entry = {
        "timestamp": datetime.datetime.now().isoformat(),
        "f2_score": metrics.get("f2_score", 0),
        "auc_roc": metrics.get("auc_roc", 0),
        "threats_detected": metrics.get("threats_detected", 0)
    }
    
    log_data = []
    if os.path.exists(eval_file):
        try:
            with open(eval_file, "r") as f:
                log_data = json.load(f)
        except Exception:
            pass
    log_data.append(log_entry)
    with open(eval_file, "w") as f:
        json.dump(log_data, f, indent=4)
        
    progress_bar.progress(100)
    status_text.success("✅ Pipeline executed successfully! Navigate to sub-pages for analytical drill-downs.")
else:
    if total_users == "N/A":
        st.warning("⚠️ Pipeline not yet run. Click 'Run Full Pipeline' to initialize models and data.")
    else:
        st.info("💡 Pipeline has been run previously. Data is loaded and models are saved.")
