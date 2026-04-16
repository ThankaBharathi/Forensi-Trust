import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import joblib
from modules.data_loader import get_cmu_keystroke_data

st.set_page_config(page_title="Keystroke Analysis", page_icon="⌨️", layout="wide")

st.title("⌨️ Keystroke Dynamics Analysis")

if not os.path.exists("models/keystroke_scores.pkl"):
    st.warning("⚠️ Pipeline not yet run. Go to Dashboard and click 'Run Full Pipeline'.")
    st.stop()

# Load data and scores
cmu_df = get_cmu_keystroke_data("data")
scores_dict = joblib.load("models/keystroke_scores.pkl")

# Dataset Stats
st.subheader("Dataset Statistics (CMU Keystroke Benchmark)")
col1, col2, col3 = st.columns(3)
col1.metric("Users Profiled", len(cmu_df['subject'].unique()))
col2.metric("Total Sessions", len(cmu_df))
col3.metric("Extracted Features", len([c for c in cmu_df.columns if c not in ['subject', 'sessionIndex', 'rep']]))

st.divider()

# User Selection
users = list(scores_dict.keys())
selected_user = st.selectbox("Select User ID to inspect:", users)

# Extract features
feature_cols = [c for c in cmu_df.columns if c not in ['subject', 'sessionIndex', 'rep']]
user_data = cmu_df[cmu_df['subject'] == selected_user]

st.subheader(f"Behavioral Profile for {selected_user}")

col_chart, col_gauge = st.columns([2, 1])

with col_chart:
    # Feature distribution chart (boxplot)
    # We select some random subset or all features?
    # To avoid overcrowding, let's plot first 10 flight/dwell features
    plot_data = pd.melt(user_data[feature_cols[:10]])
    fig_box = px.box(plot_data, x='variable', y='value', title="Dwell & Flight Time Distributions (Sample Features)")
    fig_box.update_layout(xaxis_title="Features", yaxis_title="Time (seconds)")
    st.plotly_chart(fig_box, use_container_width=True)

with col_gauge:
    # Gauge Chart for Anomaly Score
    anomaly_score = scores_dict[selected_user]
    
    fig_gauge = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = anomaly_score,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Anomalous Behavior Score"},
        gauge = {
            'axis': {'range': [0, 1]},
            'bar': {'color': "darkred"},
            'steps': [
                {'range': [0, 0.33], 'color': "lightgreen"},
                {'range': [0.33, 0.66], 'color': "gold"},
                {'range': [0.66, 1.0], 'color': "salmon"}
            ]
        }
    ))
    st.plotly_chart(fig_gauge, use_container_width=True)

st.divider()

st.subheader("Top 10 Anomalous Users (Keystroke Model)")
score_df = pd.DataFrame(list(scores_dict.items()), columns=['User ID', 'Keystroke Anomaly Score'])
score_df = score_df.sort_values(by='Keystroke Anomaly Score', ascending=False).head(10).reset_index(drop=True)

st.dataframe(score_df, use_container_width=True)
