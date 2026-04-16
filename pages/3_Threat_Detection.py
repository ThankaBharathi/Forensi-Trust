import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import joblib
from sklearn.decomposition import PCA
from modules.evaluator import get_metrics, plot_confusion_matrix, plot_roc_curve, plot_pr_curve

st.set_page_config(page_title="Threat Detection", page_icon="🎯", layout="wide")

st.title("🎯 Cross-Modal Threat Detection")

prob_path = "data/fused_features_with_probs.csv"
if not os.path.exists(prob_path):
    st.warning("⚠️ Pipeline not yet run. Go to Dashboard and click 'Run Full Pipeline'.")
    st.stop()

fused_df = pd.read_csv(prob_path)
best_tau_saved = joblib.load("models/threshold.pkl")

# Initialize session state for tau
if "tau" not in st.session_state:
    st.session_state.tau = float(best_tau_saved)

st.sidebar.header("Decision Threshold Settings")
selected_tau = st.sidebar.slider("Adjust Threshold (tau)", min_value=0.1, max_value=0.9, 
                                 value=st.session_state.tau, step=0.01)
st.session_state.tau = selected_tau

# Recompute metrics dynamically
metrics = get_metrics(fused_df, "models", selected_tau)

# Create 2 cols for top level stats
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Fused Feature Space (PCA)")
    feature_cols = [c for c in fused_df.columns if c not in ['user_id', 'label', 'ensemble_prob']]
    
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(fused_df[feature_cols])
    
    fused_df['PCA1'] = pca_result[:,0]
    fused_df['PCA2'] = pca_result[:,1]
    fused_df['User Type'] = fused_df['label'].map({0: 'Normal', 1: 'Insider'})
    
    fig_pca = px.scatter(fused_df, x='PCA1', y='PCA2', color='User Type', 
                         hover_data=['user_id'], color_discrete_map={'Normal': 'blue', 'Insider': 'red'},
                         title="2D Projection of Fused Features")
    st.plotly_chart(fig_pca, use_container_width=True)

with col2:
    st.subheader("Ensemble Performance")
    metrics_df = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1-Score", "F2-Score", "AUC-ROC", "AUPRC", "FAR", "FRR"],
        "Value": [
            f"{metrics.get('accuracy',0):.4f}", f"{metrics.get('precision',0):.4f}", 
            f"{metrics.get('recall',0):.4f}", f"{metrics.get('f1_score',0):.4f}", 
            f"{metrics.get('f2_score',0):.4f}", f"{metrics.get('auc_roc',0):.4f}", 
            f"{metrics.get('auprc',0):.4f}", f"{metrics.get('far',0):.4f}", 
            f"{metrics.get('frr',0):.4f}"
        ]
    })
    st.dataframe(metrics_df, hide_index=True, use_container_width=True)

st.divider()

col_cm, col_roc, col_pr = st.columns(3)

y_true = fused_df['label']
y_prob = fused_df['ensemble_prob']
y_pred = (y_prob >= selected_tau).astype(int)

with col_cm:
    st.plotly_chart(plot_confusion_matrix(y_true, y_pred), use_container_width=True)
with col_roc:
    st.plotly_chart(plot_roc_curve(y_true, y_prob), use_container_width=True)
with col_pr:
    st.plotly_chart(plot_pr_curve(y_true, y_prob), use_container_width=True)

st.divider()

st.subheader("Global Feature Importance (Random Forest)")
rf = joblib.load("models/rf.pkl")
importance_df = pd.DataFrame({
    'Feature': feature_cols,
    'Importance': rf.feature_importances_
}).sort_values(by='Importance', ascending=True)

fig_imp = px.bar(importance_df, x='Importance', y='Feature', orientation='h', title="Random Forest Feature Importance")
st.plotly_chart(fig_imp, use_container_width=True)

st.divider()

st.subheader("Detected Insider Threats")
fused_df['Verdict'] = y_pred
detected_insiders = fused_df[fused_df['Verdict'] == 1][['user_id', 'ensemble_prob', 'label']].sort_values(by='ensemble_prob', ascending=False)

detected_insiders['classification'] = "INSIDER THREAT"
st.dataframe(detected_insiders.rename(columns={'user_id': "User ID", 'ensemble_prob': "Threat Score", "label": "Ground Truth"}), use_container_width=True)
