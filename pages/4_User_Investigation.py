import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import joblib
from modules.report_generator import generate_user_report
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="User Investigation", page_icon="🕵️", layout="wide")

st.title("🕵️ Deep-Dive User Investigation")

prob_path = "data/fused_features_with_probs.csv"
if not os.path.exists(prob_path):
    st.warning("⚠️ Pipeline not yet run. Go to Dashboard and click 'Run Full Pipeline'.")
    st.stop()

fused_df = pd.read_csv(prob_path)
best_tau = joblib.load("models/threshold.pkl")
rf = joblib.load("models/rf.pkl")

# We only look at log features for radar chart
log_features = [
    'login_frequency', 'session_duration_avg', 'after_hours_ratio',
    'weekend_usage_ratio', 'distinct_workstations', 'file_access_count',
    'file_transfer_size_mb', 'usb_usage_count', 'email_sent_count',
    'failed_login_attempts', 'after_hours_file_access', 'data_exfil_score',
    'privilege_escalation_attempts', 'behavioral_entropy'
]

# Scale features to 0-1 range for radar chart purely for visual comparison
scaler = StandardScaler()
scaled_logs = scaler.fit_transform(fused_df[log_features])
# min-max strictly for radar
scaled_logs = (scaled_logs - scaled_logs.min(axis=0)) / (scaled_logs.max(axis=0) - scaled_logs.min(axis=0))
fused_df_radar = fused_df.copy()
fused_df_radar[log_features] = scaled_logs

all_feature_cols = [c for c in fused_df.columns if c not in ['user_id', 'label', 'ensemble_prob']]
global_importances = rf.feature_importances_

col1, col2 = st.columns([1, 2])

user_list = fused_df['user_id'].tolist()

with col1:
    search_query = st.text_input("Enter User ID to investigate (e.g. U0042):")
    
    if search_query and search_query in user_list:
        selected_user = search_query
    else:
        selected_user = st.selectbox("Or select from list:", user_list)
        
    user_data = fused_df[fused_df['user_id'] == selected_user].iloc[0]
    
    prob = user_data['ensemble_prob']
    verdict = "INSIDER THREAT" if prob >= best_tau else "NORMAL"
    
    st.subheader("Investigation Summary")
    st.metric("Threat Probability", f"{prob:.2%}")
    st.metric("Keystroke Anomaly Score", f"{user_data['s_k']:.4f}")
    st.metric("Log Anomaly Score", f"{user_data['s_l']:.4f}")
    
    color = "red" if verdict == "INSIDER THREAT" else "green"
    st.markdown(f"**Verdict:** <span style='color:{color}; font-size:24px;'>{verdict}</span>", unsafe_allow_html=True)
    
    if st.button("Generate PDF Report"):
        profile_data = user_data.to_dict()
        out_path = generate_user_report(selected_user, profile_data, prob, verdict)
        with open(out_path, "rb") as pdf_file:
            st.download_button(
                label="Download Exported Report",
                data=pdf_file,
                file_name=f"ForensiTrust_Report_{selected_user}.pdf",
                mime="application/pdf"
            )

with col2:
    st.subheader(f"Behavioral Profile Analysis for {selected_user}")
    
    # Radar Chart
    r_data = fused_df_radar[fused_df_radar['user_id'] == selected_user][log_features].iloc[0].values
    
    fig_radar = go.Figure(data=go.Scatterpolar(
      r=r_data,
      theta=log_features,
      fill='toself',
      name=selected_user,
      line_color='red' if verdict == "INSIDER THREAT" else 'blue'
    ))
    fig_radar.update_layout(
      polar=dict(
        radialaxis=dict(visible=True, range=[0, 1])
      ),
      showlegend=False,
      title=f"{selected_user} Profile relative to Global Min/Max"
    )
    st.plotly_chart(fig_radar, use_container_width=True)
    
    st.subheader("Top Contributing Features (Local Estimate)")
    # Estimate local importance by finding the feature values most standard deviations away from the mean,
    # weighted by the global feature importance of the RF.
    user_all_features = user_data[all_feature_cols].values.astype(float)
    mean_all_features = fused_df[all_feature_cols].mean().values
    std_all_features = fused_df[all_feature_cols].std().values + 1e-9
    
    z_scores = np.abs((user_all_features - mean_all_features) / std_all_features)
    local_importance = z_scores * global_importances
    
    importance_df = pd.DataFrame({
        'Feature': all_feature_cols,
        'Estimated Contribution Score': local_importance,
        'Actual Value': user_all_features
    }).sort_values('Estimated Contribution Score', ascending=False).head(5)
    
    st.table(importance_df.reset_index(drop=True))
