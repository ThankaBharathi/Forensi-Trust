import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import os
import joblib
from modules.data_loader import get_cert_simulated_data

st.set_page_config(page_title="Log Analytics", page_icon="📜", layout="wide")

st.title("📜 Enterprise Log Anomaly Detection")

if not os.path.exists("models/isolation_forest.pkl"):
    st.warning("⚠️ Pipeline not yet run. Go to Dashboard and click 'Run Full Pipeline'.")
    st.stop()

# Load Data
cert_df = get_cert_simulated_data("data")
fused_df_path = "data/fused_features.csv"

# Try to get IF scores from fused_df. If not there, compute manually using saved models
if os.path.exists(fused_df_path):
    fused_df = pd.read_csv(fused_df_path)
    if 's_l' in fused_df.columns:
        cert_df['anomaly_score'] = fused_df['s_l']
else:
    st.warning("⚠️ fused_features.csv not found. Re-run pipeline.")
    st.stop()

feature_cols = [
    'login_frequency', 'session_duration_avg', 'after_hours_ratio',
    'weekend_usage_ratio', 'distinct_workstations', 'file_access_count',
    'file_transfer_size_mb', 'usb_usage_count', 'email_sent_count',
    'failed_login_attempts', 'after_hours_file_access', 'data_exfil_score',
    'privilege_escalation_attempts', 'behavioral_entropy'
]

st.subheader("Feature Correlation Heatmap")
fig_corr = px.imshow(cert_df[feature_cols].corr(), text_auto=False, color_continuous_scale='RdBu_r', aspect="auto")
st.plotly_chart(fig_corr, use_container_width=True)

st.divider()

st.subheader("Feature Distributions (Insider vs Normal)")
selected_feature = st.selectbox("Select Feature to inspect:", feature_cols)

# Overlapping histogram
cert_df['User Type'] = cert_df['label'].map({0: 'Normal', 1: 'Insider'})
fig_hist = px.histogram(cert_df, x=selected_feature, color='User Type', barmode='overlay', 
                        opacity=0.7, color_discrete_map={'Normal': 'blue', 'Insider': 'red'},
                        title=f"Distribution of {selected_feature}")
st.plotly_chart(fig_hist, use_container_width=True)

st.divider()

st.subheader("Isolation Forest Anomaly Scores per User")
# Scatter plot colored by label
fig_scatter = px.scatter(cert_df, x=cert_df.index, y='anomaly_score', color='User Type',
                         hover_data=['user_id'], color_discrete_map={'Normal': 'blue', 'Insider': 'red'},
                         labels={'x': 'User Index', 'anomaly_score': 'Log Anomaly Score'},
                         title="Log Anomaly Scores per User")
st.plotly_chart(fig_scatter, use_container_width=True)

st.divider()

st.subheader("Top 10 Most Suspicious Users by Log Score")
top_suspicious = cert_df[['user_id', 'anomaly_score', 'label']].sort_values(by='anomaly_score', ascending=False).head(10).reset_index(drop=True)
top_suspicious['User Type'] = top_suspicious['label'].map({0: 'Normal', 1: 'Insider'})
st.dataframe(top_suspicious[['user_id', 'anomaly_score', 'User Type']], use_container_width=True)
